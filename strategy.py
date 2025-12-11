import akshare as ak
import backtrader as bt
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# ===================== 1. 自定义佣金（保留） =====================
class CustomCommission(bt.CommInfoBase):
    params = (
        ('commission', 0.00005),  # 万分之0.5
        ('min_commission', 0.1),  # 最低0.1元
        ('stocklike', True),
        ('commtype', bt.CommInfoBase.COMM_PERC),
    )

    def _getcommission(self, size, price, pseudoexec):
        turnover = abs(size) * price
        commission = turnover * self.p.commission
        return max(commission, self.p.min_commission)


# ===================== 2. RSI计算逻辑 =====================
def calculate_ths_rsi(close_series, window=14):
    delta = close_series.diff().fillna(0)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    rsi = np.full_like(close_series, np.nan, dtype=float)

    if len(close_series) > window:
        initial_gain_sum = np.sum(gain[1:window + 1])
        initial_loss_sum = np.sum(loss[1:window + 1])
        avg_gain = initial_gain_sum / window
        avg_loss = initial_loss_sum / window

        if avg_loss == 0:
            rsi[window] = 100.0
        elif avg_gain == 0:
            rsi[window] = 0.0
        else:
            rs = avg_gain / avg_loss
            rsi[window] = round(100 - (100 / (1 + rs)), 2)

        for i in range(window + 1, len(close_series)):
            avg_gain = (avg_gain * (window - 1) + gain[i]) / window
            avg_loss = (avg_loss * (window - 1) + loss[i]) / window

            if avg_loss == 0:
                current_rsi = 100.0
            elif avg_gain == 0:
                current_rsi = 0.0
            else:
                rs = avg_gain / avg_loss
                current_rsi = 100 - (100 / (1 + rs))
            rsi[i] = round(current_rsi, 2)

    return pd.Series(rsi, index=close_series.index, name="RSI14")


# ===================== 3. 策略类（增加交易记录存储） =====================
class BatchRSIStrategy(bt.Strategy):
    params = (
        ('rsi_period', 14),
        ('buy_rsi_threshold', 45),
        ('sell_rsi_threshold', 65),
        ('batch_num', 4),
        ('trade_percent', 100),
    )

    def __init__(self):
        # 基础变量
        self.current_batch = 0
        self.order = None
        self.total_target_size = None
        self.single_batch_size = None
        self.first_run = True
        self.close_series = []
        self.rsi_series = None
        self.bar_index = 0

        # 新增：用于可视化的记录
        self.buy_points = []  # 存储买入点 (日期, 价格, RSI)
        self.sell_points = []  # 存储卖出点 (日期, 价格, RSI)
        self.net_values = []  # 存储净值变化 (日期, 净值)

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            current_date = self.data.datetime.date(0)
            if order.isbuy():
                self.current_batch += 1
                # 记录买入点
                self.buy_points.append((
                    current_date,
                    order.executed.price,
                    self.current_rsi
                ))
                self.log(
                    f'✅ 买入成交 | 价格：{order.executed.price:.4f} | 批次：{self.current_batch}/4 | 剩余资金：{self.broker.getcash():.2f}')
            elif order.issell():
                self.current_batch -= 1
                # 记录卖出点
                self.sell_points.append((
                    current_date,
                    order.executed.price,
                    self.current_rsi
                ))
                self.log(
                    f'❌ 卖出成交 | 价格：{order.executed.price:.4f} | 批次：{self.current_batch}/4 | 剩余资金：{self.broker.getcash():.2f}')
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log(f'⚠️ 订单失败 | 状态：{order.status}')
        self.order = None

    def log(self, txt, dt=None):
        dt = dt or self.data.datetime.date(0)
        print(f'[{dt}] {txt}')

    def next(self):
        current_close = self.data.close[0]
        current_date = self.data.datetime.date(0)
        self.close_series.append(current_close)
        self.bar_index = len(self.close_series) - 1

        # 记录净值（每个K线都记录，用于绘制净值曲线）
        self.net_values.append((current_date, self.broker.getvalue()))

        # 初始化
        if self.first_run:
            init_cash = self.broker.startingcash
            self.total_target_size = (init_cash * self.params.trade_percent / 100) / current_close
            self.single_batch_size = round(self.total_target_size / self.params.batch_num, 2)
            self.log(f"📌 初始化 | 总仓位：{self.total_target_size:.2f} | 单批：{self.single_batch_size:.2f}")
            self.first_run = False

        # 计算RSI
        self.current_rsi = 0.0
        if len(self.close_series) >= self.params.rsi_period + 1:
            close_series = pd.Series(self.close_series)
            self.rsi_series = calculate_ths_rsi(close_series, window=self.params.rsi_period)
            self.current_rsi = self.rsi_series.iloc[self.bar_index] if not np.isnan(
                self.rsi_series.iloc[self.bar_index]) else 0.0
            self.log(f'🔍 当前RSI：{self.current_rsi:.2f} | 收盘价：{current_close:.4f}')

        # 交易逻辑前置检查
        if self.order or self.single_batch_size is None or self.current_rsi == 0:
            return

        current_position = round(self.position.size, 2)

        # 买入逻辑
        if self.current_rsi < self.params.buy_rsi_threshold and self.current_batch < self.params.batch_num:
            remaining_buy = (self.params.batch_num - self.current_batch) * self.single_batch_size
            buy_size = min(self.single_batch_size, remaining_buy)
            if buy_size > 0:
                self.order = self.buy(size=buy_size)
                self.log(
                    f'📥 触发买入 | RSI：{self.current_rsi} | 买入：{buy_size}份 | 待买：{self.params.batch_num - self.current_batch}/4')

        # 卖出逻辑
        elif self.current_rsi > self.params.sell_rsi_threshold and self.current_batch > 0:
            sell_size = min(self.single_batch_size, current_position)
            if sell_size > 0:
                self.order = self.sell(size=sell_size)
                self.log(f'📤 触发卖出 | RSI：{self.current_rsi} | 卖出：{sell_size}份 | 待卖：{self.current_batch}/4')

        else:
            self.log(f'ℹ️ 无交易 | RSI：{self.current_rsi} | 仓位：{current_position} | 批次：{self.current_batch}/4')


# ===================== 4. 数据获取 =====================
def get_etf_weekly_price(fund_code):
    df = ak.fund_etf_hist_em(
        symbol=fund_code,
        period="weekly",
        start_date="20190118",
        end_date="20251211",
        adjust="qfq"
    )
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)
    return df


# ===================== 5. 可视化函数（新增） =====================
def plot_performance(strategy, init_cash):
    """绘制净值曲线和买卖点"""
    # 提取数据
    dates = [item[0] for item in strategy.net_values]
    net_values = [item[1] for item in strategy.net_values]
    # 计算相对净值（初始资金为1）
    relative_net = [v / init_cash for v in net_values]

    # 创建画布
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})

    # 1. 绘制净值曲线和价格曲线
    ax1.plot(dates, relative_net, label='策略净值（初始=1）', color='blue', linewidth=2)
    ax1_twin = ax1.twinx()  # 双Y轴
    ax1_twin.plot(dates, [p[1] for p in strategy.net_values[:len(strategy.close_series)]],
                  label='ETF价格', color='gray', alpha=0.6, linestyle='--')

    # 标记买卖点
    if strategy.buy_points:
        buy_dates = [p[0] for p in strategy.buy_points]
        buy_prices = [p[1] / init_cash for p in strategy.buy_points]  # 转换为相对净值坐标
        ax1.scatter(buy_dates, buy_prices, color='green', label='买入点',
                    marker='^', s=80, zorder=3)

    if strategy.sell_points:
        sell_dates = [p[0] for p in strategy.sell_points]
        sell_prices = [p[1] / init_cash for p in strategy.sell_points]
        ax1.scatter(sell_dates, sell_prices, color='red', label='卖出点',
                    marker='v', s=80, zorder=3)

    # 设置ax1属性
    ax1.set_title('策略净值曲线与买卖点分布', fontsize=14)
    ax1.set_ylabel('相对净值', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    # 2. 绘制RSI指标
    if strategy.rsi_series is not None and len(strategy.rsi_series) > 0:
        rsi_values = strategy.rsi_series.values
        ax2.plot(dates[-len(rsi_values):], rsi_values, label='RSI', color='purple')
        ax2.axhline(y=45, color='green', linestyle='--', alpha=0.5, label='买入阈值(45)')
        ax2.axhline(y=65, color='red', linestyle='--', alpha=0.5, label='卖出阈值(65)')
        ax2.set_ylabel('RSI值', fontsize=12)
        ax2.set_xlabel('日期', fontsize=12)
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.legend(loc='upper left')
        ax2.set_ylim(0, 100)  # RSI值范围固定在0-100

    # 调整布局
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# ===================== 6. 主函数 =====================
def main():
    ETF_CODE = "512890"  # 红利低波ETF
    INIT_CASH = 100000.0

    etf_weekly_data = get_etf_weekly_price(ETF_CODE)
    if etf_weekly_data is None or etf_weekly_data.empty:
        print("❌ 无有效周线数据，退出回测")
        return

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(INIT_CASH)
    cerebro.broker.addcommissioninfo(CustomCommission())
    cerebro.addstrategy(BatchRSIStrategy)

    data_feed = bt.feeds.PandasData(
        dataname=etf_weekly_data,
        timeframe=bt.TimeFrame.Weeks,
        compression=1,
        datetime=0,
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5
    )
    cerebro.adddata(data_feed)
    cerebro.broker.set_shortcash(False)

    print("\n" + "=" * 70)
    print(f"📈 回测启动 | ETF：{ETF_CODE} | 初始资金：{INIT_CASH:.2f}元")
    print(f"⚙️ 策略：同花顺14周RSI<45分批买满4批 | RSI>65分批卖空4批")
    print("=" * 70 + "\n")
    results = cerebro.run()  # 保存策略运行结果
    strategy_instance = results[0]  # 获取策略实例

    final_cash = cerebro.broker.getvalue()
    profit = final_cash - INIT_CASH
    profit_rate = (profit / INIT_CASH) * 100
    print("\n" + "=" * 70)
    print(f"📊 回测结果 | 最终资金：{final_cash:.2f}元")
    print(f"💰 总收益：{profit:.2f}元 | 收益率：{profit_rate:.2f}%")
    print("=" * 70)

    # 打印买卖点记录
    print("\n" + "=" * 70)
    print("📝 买入点记录：")
    print(f"{'日期':<15} {'价格':<10} {'RSI值':<10}")
    print("-" * 40)
    for point in strategy_instance.buy_points:
        print(f"{str(point[0]):<15} {point[1]:<10.4f} {point[2]:<10.2f}")

    print("\n📝 卖出点记录：")
    print(f"{'日期':<15} {'价格':<10} {'RSI值':<10}")
    print("-" * 40)
    for point in strategy_instance.sell_points:
        print(f"{str(point[0]):<15} {point[1]:<10.4f} {point[2]:<10.2f}")
    print("=" * 70 + "\n")

    # 绘制增强可视化图表
    plot_performance(strategy_instance, INIT_CASH)

    cerebro.plot()


if __name__ == '__main__':
    main()
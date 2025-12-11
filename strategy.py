import akshare as ak
import backtrader as bt
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.dates import date2num, DateFormatter
import mplfinance.original_flavor as mpf  # 用于绘制K线图

# 设置中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial Unicode MS"]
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


# ===================== 2. RSI计算逻辑（保留） =====================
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


# ===================== 3. 改造后的RSI策略（增加买卖点和净值记录） =====================
class BatchRSIStrategy(bt.Strategy):
    params = (
        ('rsi_period', 14),
        ('buy_rsi_threshold', 45),
        ('sell_rsi_threshold', 65),
        ('batch_num', 4),
        ('trade_percent', 100),
    )

    def __init__(self):
        # 策略变量
        self.current_batch = 0
        self.order = None
        self.total_target_size = None
        self.single_batch_size = None
        self.first_run = True
        self.close_series = []
        self.rsi_series = None
        self.bar_index = 0

        # 新增：记录买卖点和净值
        self.buy_signals = []  # 格式：(日期, 价格)
        self.sell_signals = []  # 格式：(日期, 价格)
        self.net_value = []  # 格式：(日期, 净值)

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status == order.Completed:
            # 记录买卖点
            trade_date = self.data.datetime.date(0)
            trade_price = order.executed.price
            if order.isbuy():
                self.current_batch += 1
                self.buy_signals.append((trade_date, trade_price))
                self.log(
                    f'✅ 买入成交 | 价格：{trade_price:.4f} | 批次：{self.current_batch}/4 | 剩余资金：{self.broker.getcash():.2f}')
            elif order.issell():
                self.current_batch -= 1
                self.sell_signals.append((trade_date, trade_price))
                self.log(
                    f'❌ 卖出成交 | 价格：{trade_price:.4f} | 批次：{self.current_batch}/4 | 剩余资金：{self.broker.getcash():.2f}')
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log(f'⚠️ 订单失败 | 状态：{order.status}')
        self.order = None

    def log(self, txt, dt=None):
        dt = dt or self.data.datetime.date(0)
        print(f'[{dt}] {txt}')

    def next(self):
        # 记录每日净值
        current_date = self.data.datetime.date(0)
        current_value = self.broker.getvalue()
        self.net_value.append((current_date, current_value))

        # 原有逻辑
        current_close = self.data.close[0]
        self.close_series.append(current_close)
        self.bar_index = len(self.close_series) - 1

        if self.first_run:
            init_cash = self.broker.startingcash
            self.total_target_size = (init_cash * self.params.trade_percent / 100) / current_close
            self.single_batch_size = round(self.total_target_size / self.params.batch_num, 2)
            self.log(f"📌 初始化 | 总仓位：{self.total_target_size:.2f} | 单批：{self.single_batch_size:.2f}")
            self.first_run = False

        current_rsi = 0.0
        if len(self.close_series) >= self.params.rsi_period + 1:
            close_series = pd.Series(self.close_series)
            self.rsi_series = calculate_ths_rsi(close_series, window=self.params.rsi_period)
            current_rsi = self.rsi_series.iloc[self.bar_index] if not np.isnan(
                self.rsi_series.iloc[self.bar_index]) else 0.0
            self.log(f'🔍 当前RSI：{current_rsi:.2f} | 收盘价：{current_close:.4f}')

        if self.order or self.single_batch_size is None or current_rsi == 0:
            return

        current_position = round(self.position.size, 2)

        # 买入逻辑
        if current_rsi < self.params.buy_rsi_threshold and self.current_batch < self.params.batch_num:
            remaining_buy = (self.params.batch_num - self.current_batch) * self.single_batch_size
            buy_size = min(self.single_batch_size, remaining_buy)
            if buy_size > 0:
                self.order = self.buy(size=buy_size)
                self.log(
                    f'📥 触发买入 | RSI：{current_rsi} | 买入：{buy_size}份 | 待买：{self.params.batch_num - self.current_batch}/4')

        # 卖出逻辑
        elif current_rsi > self.params.sell_rsi_threshold and self.current_batch > 0:
            sell_size = min(self.single_batch_size, current_position)
            if sell_size > 0:
                self.order = self.sell(size=sell_size)
                self.log(f'📤 触发卖出 | RSI：{current_rsi} | 卖出：{sell_size}份 | 待卖：{self.current_batch}/4')

        else:
            self.log(f'ℹ️ 无交易 | RSI：{current_rsi} | 仓位：{current_position} | 批次：{self.current_batch}/4')


# ===================== 4. 获取日线数据 =====================
def get_etf_daily_price(fund_code):
    """获取ETF日线数据（修改为日线）"""
    df = ak.fund_etf_hist_em(
        symbol=fund_code,
        period="daily",  # 改为日线
        start_date="20190118",
        end_date="20251211",
        adjust="qfq"
    )
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期").reset_index(drop=True)
    return df


# ===================== 5. 绘制买卖点和净值曲线 =====================
def plot_results(strategy, df):
    """绘制日线图（带买卖点）和净值曲线"""
    # 转换日期格式为matplotlib可识别的数值
    df['date_num'] = df['日期'].apply(date2num)

    # 1. 绘制K线图并标记买卖点
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 绘制K线
    mpf.candlestick_ohlc(
        ax1,
        df[['date_num', '开盘价', '最高价', '最低价', '收盘价']].values,
        width=0.6,
        colorup='red',
        colordown='green',
        alpha=0.8
    )

    # 标记买入点（绿色三角形）
    for date, price in strategy.buy_signals:
        if date in df['日期'].values:
            idx = df[df['日期'] == date].index[0]
            ax1.plot(df['date_num'].iloc[idx], price, '^', color='green', markersize=10,
                     label='买入' if idx == 0 else "")

    # 标记卖出点（红色三角形）
    for date, price in strategy.sell_signals:
        if date in df['日期'].values:
            idx = df[df['日期'] == date].index[0]
            ax1.plot(df['date_num'].iloc[idx], price, 'v', color='red', markersize=10, label='卖出' if idx == 0 else "")

    ax1.set_title('ETF日线图（带买卖点）')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('价格')
    ax1.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
    ax1.grid(True)
    ax1.legend()

    # 2. 绘制净值曲线
    net_value_df = pd.DataFrame(strategy.net_value, columns=['日期', '净值'])
    net_value_df['日期_num'] = net_value_df['日期'].apply(date2num)
    ax2.plot(net_value_df['日期_num'], net_value_df['净值'], color='blue', label='账户净值')
    ax2.set_title('账户净值曲线')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('净值（元）')
    ax2.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.show()


# ===================== 6. 主函数 =====================
def main():
    ETF_CODE = "512890"  # 中证传媒ETF
    INIT_CASH = 100000.0

    # 获取日线数据
    etf_daily_data = get_etf_daily_price(ETF_CODE)
    if etf_daily_data is None or etf_daily_data.empty:
        print("❌ 无有效日线数据，退出回测")
        return

    # 初始化backtrader
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(INIT_CASH)

    # 添加佣金
    comm_info = CustomCommission()
    cerebro.broker.addcommissioninfo(comm_info)

    # 添加策略
    cerebro.addstrategy(BatchRSIStrategy)

    # 加载日线数据
    data_feed = bt.feeds.PandasData(
        dataname=etf_daily_data,
        timeframe=bt.TimeFrame.Days,  # 改为日线
        compression=1,
        datetime=0,  # 日期列索引
        open=1,
        high=2,
        low=3,
        close=4,
        volume=5
    )
    cerebro.adddata(data_feed)

    # 配置
    cerebro.broker.set_shortcash(False)

    # 运行回测
    print("\n" + "=" * 70)
    print(f"📈 回测启动 | ETF：{ETF_CODE} | 初始资金：{INIT_CASH:.2f}元")
    print(f"⚙️ 策略：同花顺14日RSI<45分批买满4批 | RSI>65分批卖空4批")
    print("=" * 70 + "\n")
    results = cerebro.run()  # 获取策略实例
    strategy = results[0]  # 提取策略对象

    # 输出结果
    final_cash = cerebro.broker.getvalue()
    profit = final_cash - INIT_CASH
    profit_rate = (profit / INIT_CASH) * 100
    print("\n" + "=" * 70)
    print(f"📊 回测结果 | 最终资金：{final_cash:.2f}元")
    print(f"💰 总收益：{profit:.2f}元 | 收益率：{profit_rate:.2f}%")
    print("=" * 70)

    # 绘制自定义图表（买卖点+净值曲线）
    plot_results(strategy, etf_daily_data)


if __name__ == '__main__':
    main()
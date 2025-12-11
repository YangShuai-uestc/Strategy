import akshare as ak
import pandas as pd
import numpy as np

# ===================== 1. 获取512890周线数据（前复权，和同花顺一致） =====================
fund_etf_hist_em_df = ak.fund_etf_hist_em(
    symbol="512890",
    period="weekly",  # 周线（和同花顺周线周期一致）
    start_date="20240101",
    end_date="20251211",
    adjust="qfq"  # 前复权（同花顺默认）
)

# 数据预处理：确保日期列格式正确，重置索引
fund_etf_hist_em_df["日期"] = pd.to_datetime(fund_etf_hist_em_df["日期"])
fund_etf_hist_em_df = fund_etf_hist_em_df.sort_values("日期").reset_index(drop=True)
print("✅ 获取的周线原始数据（前几行）：")
print(fund_etf_hist_em_df[["日期", "开盘", "最高", "最低", "收盘", "成交量"]].head())


# ===================== 2. 同花顺/通达信RSI14计算函数（核心改造） =====================
def calculate_ths_rsi(close_series, window=14):
    """
    同花顺/通达信官方14周期RSI计算逻辑：
    - 初始14期：简单平均（SMA）
    - 后续周期：指数移动平均（EMA）平滑（α=1/14）
    """
    # 步骤1：计算涨跌额（Δ = 本周收盘价 - 上周收盘价）
    delta = close_series.diff()  # 第一行为NaN（无上周数据）
    delta = delta.fillna(0)  # 第一行涨跌额设为0

    # 步骤2：分离上涨额（gain）和下跌额（loss，取绝对值）
    gain = np.where(delta > 0, delta, 0)  # 上涨额：仅保留正的涨跌额
    loss = np.where(delta < 0, -delta, 0)  # 下跌额：仅保留负的涨跌额（取绝对值）

    # 初始化RSI数组（默认NaN，前14期无RSI值）
    rsi = np.full_like(close_series, np.nan, dtype=float)

    # 步骤3：计算初始14期（第15根K线，索引=window）的SMA
    if len(close_series) > window:
        # 初始14个涨跌额的总和
        initial_gain_sum = np.sum(gain[1:window + 1])  # 跳过第一行的0，取1~14行（14个涨跌额）
        initial_loss_sum = np.sum(loss[1:window + 1])

        # 初始平均上涨/下跌额（SMA）
        avg_gain = initial_gain_sum / window
        avg_loss = initial_loss_sum / window

        # 计算第一个RSI值（第15根K线，索引=window）
        if avg_loss == 0:
            rsi[window] = 100.0
        elif avg_gain == 0:
            rsi[window] = 0.0
        else:
            rs = avg_gain / avg_loss
            rsi[window] = round(100 - (100 / (1 + rs)), 2)

        # 步骤4：后续周期（索引>window）：EMA平滑更新
        for i in range(window + 1, len(close_series)):
            # EMA公式：新平均值 = (前平均值×(window-1) + 当期值) / window
            avg_gain = (avg_gain * (window - 1) + gain[i]) / window
            avg_loss = (avg_loss * (window - 1) + loss[i]) / window

            # 计算RS和RSI（防除零）
            if avg_loss == 0:
                current_rsi = 100.0
            elif avg_gain == 0:
                current_rsi = 0.0
            else:
                rs = avg_gain / avg_loss
                current_rsi = 100 - (100 / (1 + rs))

            rsi[i] = round(current_rsi, 2)  # 保留2位小数（和同花顺一致）

    return pd.Series(rsi, index=close_series.index, name="RSI14")


# ===================== 3. 计算RSI14并合并到数据框 =====================
fund_etf_hist_em_df["RSI14"] = calculate_ths_rsi(fund_etf_hist_em_df["收盘"], window=14)

# ===================== 4. 输出结果（方便和同花顺对比） =====================
print("\n" + "=" * 80)
print("📊 512890周线 + 同花顺/通达信RSI14（关键列）：")
print("=" * 80)
result_df = fund_etf_hist_em_df[["日期", "收盘", "RSI14"]].tail(20)  # 打印最近20周数据
print(result_df)

# 可选：保存结果到Excel，方便和同花顺逐行对比
# fund_etf_hist_em_df.to_excel("512890_周线_RSI14_同花顺算法.xlsx", index=False)
# print("\n✅ 结果已保存到Excel文件，可直接和同花顺对比！")
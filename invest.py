import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
import pandas as pd

# 理想化投资曲线（可自定义参数）模型模拟
# === Win11 中文支持 ===
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def calculate_monthly_details(years, initial, monthly_invest, annual_return):
    """计算每月详细数据"""
    semi_rate = annual_return / 2  # 半年利率
    periods = years * 2  # 半年周期数
    g = (1 + semi_rate) ** (1 / 6)  # 月度等效增长因子（基于半年复利）

    # 存储每月数据
    monthly_data = []

    # 初始状态
    total_balance = initial
    monthly_data.append({
        '月份': 0,
        '月初本金': 0,
        '当月定投': 0,
        '月末本金': initial,
        '月末总资产': initial,
        '当月收益': 0
    })

    # 计算每个半年周期的数据
    for period in range(periods):
        # 计算半年开始时的本金
        period_start_principal = total_balance

        # 上期余额完整增长一个半年
        total_balance *= (1 + semi_rate)

        # 计算半年内的收益（仅来自之前本金的增长）
        period_gain_from_principal = total_balance - period_start_principal

        # 本半年6笔定投
        sip_value = 0
        for hold_months in range(6, 0, -1):
            sip_value += monthly_invest * (g ** hold_months)

        # 计算定投产生的收益
        sip_gain = sip_value - monthly_invest * 6

        total_balance += sip_value

        # 记录这6个月的数据
        for month_in_period in range(6):
            month_number = period * 6 + month_in_period + 1
            invested_this_month = monthly_invest if month_in_period == 0 else 0

            # 计算月末总资产（线性插值）
            if month_in_period == 5:  # 最后一个月末
                month_end_value = total_balance
            else:
                # 简化处理：假设线性增长
                next_period_value = total_balance - sip_value + \
                                    sum(monthly_invest * (g ** (6 - i)) for i in range(month_in_period + 1, 6))
                month_end_value = period_start_principal * (1 + semi_rate) ** ((month_in_period + 1) / 6) + \
                                  sum(monthly_invest * (g ** max(0, month_in_period + 1 - i))
                                      for i in range(1, month_in_period + 2))

            # 计算月初本金
            if month_number == 1:
                start_principal = initial
            else:
                start_principal = monthly_data[-1]['月末本金']

            # 计算当月收益（简化计算）
            if month_number <= 6:
                # 第一个半年的前几个月
                month_gain = (period_gain_from_principal + sip_gain) / 6
            else:
                month_gain = (period_gain_from_principal + sip_gain) / 6

            monthly_data.append({
                '月份': month_number,
                '月初本金': start_principal,
                '当月定投': invested_this_month,
                '月末本金': start_principal + invested_this_month,
                '月末总资产': month_end_value,
                '当月收益': month_gain
            })

    return monthly_data


def main():
    # ========== 用户输入 ==========
    try:
        years = int(input("请输入投资年数（整数，如10）: "))
        initial = float(input("请输入初始本金（元，如200000）: "))
        monthly_invest = float(input("请输入每月定投金额（元，如5000）: "))
        annual_return = float(input("请输入年化收益率（%，如20 表示20%）: ")) / 100
    except ValueError:
        print("输入格式错误，请输入数字！")
        return

    # ========== 参数设置 ==========
    semi_rate = annual_return / 2  # 半年利率
    periods = years * 2  # 半年周期数
    g = (1 + semi_rate) ** (1 / 6)  # 月度等效增长因子（基于半年复利）

    # ========== 模拟过程 ==========
    total_balance = initial
    half_year_balances = [initial]  # 记录每个半年末的资产

    print("\n正在计算中...\n")

    for period in range(periods):
        # 1. 上期余额完整增长一个半年
        total_balance *= (1 + semi_rate)

        # 2. 本半年6笔定投（假设月初投入，分别持有6~1个月）
        sip_value = 0
        for hold_months in range(6, 0, -1):  # 6,5,4,3,2,1
            sip_value += monthly_invest * (g ** hold_months)

        total_balance += sip_value
        half_year_balances.append(total_balance)

    # ========== 构造月度曲线（用于绘图）==========
    monthly_values = [initial]
    for i in range(periods):
        start_val = half_year_balances[i]
        end_val = half_year_balances[i + 1]
        # 在每个半年内线性插值得到6个月的近似值（仅用于平滑绘图）
        for m in range(1, 7):
            val = start_val + (end_val - start_val) * (m / 6)
            monthly_values.append(val)

    final_value = monthly_values[-1]

    # ========== 输出结果 ==========
    print(f"📊 投资参数:")
    print(f"   - 投资年限: {years} 年")
    print(f"   - 初始本金: ¥{initial:,.0f}")
    print(f"   - 月定投: ¥{monthly_invest:,.0f}")
    print(f"   - 年化收益率: {annual_return:.1%}")
    print(f"\n💰 {years}年后总资产: ¥{final_value:,.2f}")
    print(f"📈 总投入本金: ¥{initial + monthly_invest * 12 * years:,.0f}")
    print(f"💵 累计收益: ¥{final_value - (initial + monthly_invest * 12 * years):,.2f}")

    # ========== 生成每月明细数据 ==========
    monthly_details = calculate_monthly_details(years, initial, monthly_invest, annual_return)

    # 转换为DataFrame并保存到Excel
    df = pd.DataFrame(monthly_details)
    df['月份'] = df['月份'].astype(int)
    df[['月初本金', '当月定投', '月末本金', '月末总资产', '当月收益']] = df[
        ['月初本金', '当月定投', '月末本金', '月末总资产', '当月收益']].round(2)

    # 保存到Excel文件
    filename = f'定投明细_{years}年.xlsx'
    df.to_excel(filename, index=False, engine='openpyxl')
    print(f"\n✅ 每月明细已保存至: {filename}")

    # ========== 绘图 ==========
    months_total = years * 12
    time_years = np.arange(0, months_total + 1) / 12

    # 创建交互式图表
    fig, ax = plt.subplots(figsize=(14, 8))

    # 绘制定投增长曲线
    plt.plot(time_years, monthly_values, color='darkred', linewidth=2.5, label='总资产')

    # 计算总投入本金曲线
    total_investments = []
    for i in range(len(monthly_values)):
        month = i // 12 if i > 0 else 0
        total_investment = initial + monthly_invest * (i % 12) if i < 12 else initial + monthly_invest * 12 * (month)
        if i >= 12:
            total_investment += monthly_invest * (i % 12)
        total_investments.append(total_investment)

    # 绘制总投入本金曲线
    plt.plot(time_years, total_investments, color='blue', linewidth=2.0, linestyle='--', label='总投入本金')

    # 添加图例
    plt.legend(loc='upper left')

    # 设置标题和标签
    plt.title(f'{years}年定投增长曲线（精细化半年复利）\n'
              f'初始¥{initial:,.0f} + 月投¥{monthly_invest:,.0f} + 年化{annual_return:.0%}', fontsize=14)
    plt.xlabel('时间（年）')
    plt.ylabel('账户资产（万元）')  # 修改为万元

    # 禁用科学计数法，使用万元单位
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x / 10000:.0f}'))

    # 标注终点
    plt.annotate(f'{years}年: ¥{final_value:,.0f}',
                 xy=(years, final_value),
                 xytext=(years * 0.7, final_value * 0.85),
                 arrowprops=dict(arrowstyle='->', color='red'))

    # ========== 每5年标注资产 ==========
    # 在总资产曲线上方标注（分两行显示，使用绝对值偏移）
    for year in range(5, years, 5):
        month_index = year * 12
        if month_index < len(monthly_values) and month_index < len(total_investments):
            asset_value = monthly_values[month_index]
            investment_value = total_investments[month_index]

            # 统一设置标注位置在左上方固定偏移
            text_x = year - 0.3  # 向左偏移0.3年

            # 使用绝对值偏移，避免重叠
            # 资产总额标注位置（上一行）
            text_y_asset = asset_value + 100000  # 固定向上偏移10万元

            # 投入本金标注位置（下一行）
            text_y_investment = text_y_asset * 0.5  #

            # 标注总资产
            plt.annotate(f'{year}年: ¥{asset_value:,.0f}',
                         xy=(year, asset_value),
                         xytext=(text_x, text_y_asset),
                         arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7),
                         ha='right',
                         fontsize=9,
                         color='darkblue')

            # 标注总投入本金
            plt.annotate(f'¥{investment_value:,.0f}',
                         xy=(year, investment_value),
                         xytext=(text_x, text_y_investment),
                         arrowprops=dict(arrowstyle='->', color='green', alpha=0.7),
                         ha='right',
                         fontsize=9,
                         color='darkgreen')

    # 使图表可交互
    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    main()

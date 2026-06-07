"""深度拆解：策略到底在买什么，为什么收益这么高"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from config import SECTOR_POOL, StrategyConfig
from data_loader import load_all_daily, load_daily
from signals import compute_all_signals
from engine.backtest import run_backtest

daily_data = load_all_daily(SECTOR_POOL)
bench_df = load_daily("沪深300", "sh.000300")
if not bench_df.empty:
    daily_data["沪深300"] = bench_df

cfg = StrategyConfig()
cfg.ma_short = 20
cfg.ma_long = 200
cfg.warmup_days = 200
close = {name: daily_data[name]['close'] for name in daily_data if 'close' in daily_data[name].columns}

print("=" * 70)
print("  MA(20,200) 策略交易行为深度拆解")
print("=" * 70)

# ---- 1. 完整回测获取所有交易 ----
result = run_backtest(daily_data, cfg, verbose=False)

buy_trades = [t for t in result.trades if t.action == "BUY"]
sell_trades = [t for t in result.trades if t.action in ("SELL", "STOP")]

# ---- 2. 哪些行业被买得最多？ ----
print("\n" + "=" * 70)
print("  1. 行业交易频率排名")
print("=" * 70)

buy_counter = Counter(t.symbol for t in buy_trades)
sell_counter = Counter(t.symbol for t in sell_trades)

# 每个行业的累计收益
sector_pnl = defaultdict(float)
for t in sell_trades:
    sector_pnl[t.symbol] += t.ret

# 每个行业的总持仓天数
buy_dates = defaultdict(list)
sell_dates = defaultdict(list)
for t in result.trades:
    if t.action == "BUY":
        buy_dates[t.symbol].append(t.date)
    else:
        sell_dates[t.symbol].append(t.date)

sector_hold_days = {}
for name in buy_dates:
    total_days = 0
    for b, s in zip(buy_dates[name], sell_dates[name]):
        total_days += (s - b).days
    sector_hold_days[name] = total_days

print(f"  {'行业':<12} {'买入次数':>6} {'卖出次数':>6} {'累计收益%':>10} {'总持天':>7} {'日均收益%':>10}")
print("  " + "-" * 58)
rows = []
for name in sorted(buy_counter.keys()):
    pnl = sector_pnl[name] * 100
    holds = sector_hold_days.get(name, 0)
    daily = pnl / holds if holds > 0 else 0
    rows.append((name, buy_counter[name], sell_counter[name], pnl, holds, daily))
rows.sort(key=lambda x: x[3], reverse=True)

for name, buys, sells, pnl, holds, daily in rows:
    print(f"  {name:<12} {buys:>6} {sells:>6} {pnl:>+9.1f}% {holds:>7} {daily:>+9.4f}%")

# ---- 3. 每个行业最赚钱/最亏钱的单笔交易 ----
print("\n" + "=" * 70)
print("  2. 每个行业的最佳/最差单笔交易")
print("=" * 70)
for name in sorted(sector_pnl.keys()):
    sector_sells = [t for t in sell_trades if t.symbol == name]
    if not sector_sells:
        continue
    best = max(sector_sells, key=lambda t: t.ret)
    worst = min(sector_sells, key=lambda t: t.ret)
    print(f"  {name:<12}  最佳: {str(best.date)[:10]} {best.ret*100:>+8.2f}%  "
          f"最差: {str(worst.date)[:10]} {worst.ret*100:>+8.2f}%")


# ---- 4. 策略的实际持仓变化 —— 选几个关键年份看 ----
print("\n" + "=" * 70)
print("  3. 关键年份持仓变化 — 策略在买什么？")
print("=" * 70)

# 重建每日持仓
all_trades_sorted = sorted(result.trades, key=lambda t: t.date)
daily_holdings = {}  # date -> set of symbols
current_holds = set()
for t in all_trades_sorted:
    if t.action == "BUY":
        current_holds.add(t.symbol)
    else:
        current_holds.discard(t.symbol)
    daily_holdings[t.date] = current_holds.copy()

eq = result.equity_curve
td = eq.index

# 扩展到所有交易日
def get_holdings_at(date):
    """找到该日期之前的最后一次交易确定的持仓"""
    # 找最近的交易日
    trade_dates = sorted(daily_holdings.keys())
    result_holds = set()
    for d in trade_dates:
        if d <= date:
            result_holds = daily_holdings[d]
        else:
            break
    return result_holds

for year in [2016, 2018, 2020, 2022, 2024, 2025]:
    print(f"\n  --- {year}年 ---")
    # 每季度第一天
    for q in range(1, 5):
        q_start = pd.Timestamp(f"{year}-{q*3-2:02d}-01")
        # 找最近交易日
        holdings = get_holdings_at(q_start)
        if holdings:
            holds_str = ", ".join(sorted(holdings))
            # 如果太多，只显示前8个
            if len(holdings) > 8:
                holds_str = ", ".join(sorted(list(holdings)[:8])) + f" ...(+{len(holdings)-8})"
            print(f"    Q{q} ({q_start.strftime('%m-%d')}): {len(holdings):2d}只 — {holds_str}")
        else:
            print(f"    Q{q} ({q_start.strftime('%m-%d')}): 0只 (空仓)")


# ---- 5. 行业轮动模式 —— 是否成功在行业间切换 ----
print("\n" + "=" * 70)
print("  4. 行业轮动热力图 — 每年各行业的信号占比")
print("=" * 70)

signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)

# 对每个行业，计算每年的信号=1天数占比(仅统计有数据的)
print(f"  {'行业':<12}", end="")
for y in range(2016, 2027):
    print(f" {y:>6}", end="")
print(f"  {'累计%':>8}")
print("  " + "-" * (12 + 7*12))

for name in sorted(signals.keys()):
    sig = signals[name]
    print(f"  {name:<12}", end="")
    total_pct = 0
    for y in range(2016, 2027):
        y_sig = sig[sig.index.year == y]
        if len(y_sig) >= 50:  # 只有足够数据才统计
            pct = y_sig.mean() * 100
            total_pct += pct
            # 根据值显示不同强度
            if pct > 50:
                bar = "▓"
            elif pct > 30:
                bar = "█"
            elif pct > 15:
                bar = "▓"
            elif pct > 5:
                bar = "▒"
            elif pct > 0:
                bar = "░"
            else:
                bar = " "
            print(f" {pct:>5.0f}%{bar}", end="")
        else:
            print(f" {'--':>6}", end="")
    print()


# ---- 6. 为什么MA(20)比MA(50)好？—— 关键差异分析 ----
print("\n" + "=" * 70)
print("  5. MA(20) vs MA(50) — 为什么更短的均线效果更好？")
print("=" * 70)

# 用一个代表性行业（科技100）来分析两次信号差异
test_sector = "科技100"
if test_sector in close:
    ser = close[test_sector]
    sig_20 = signals[test_sector]  # MA(20,200)
    sig_50 = compute_all_signals(daily_data, 50, 200, 20)[test_sector]  # MA(50,200)

    # 统计差异
    common_idx = sig_20.index.intersection(sig_50.index)
    s20 = sig_20[common_idx]
    s50 = sig_50[common_idx]

    both_on = ((s20 == 1) & (s50 == 1)).sum()
    both_off = ((s20 == 0) & (s50 == 0)).sum()
    only_20 = ((s20 == 1) & (s50 == 0)).sum()
    only_50 = ((s20 == 0) & (s50 == 1)).sum()

    print(f"  以'{test_sector}'为例:")
    print(f"    两者一致: on={both_on}天, off={both_off}天")
    print(f"    MA20独有信号: {only_20}天 — MA(20)更早入场或更晚出场")
    print(f"    MA50独有信号: {only_50}天 — MA(50)更保守")

    # 计算MA20独有信号的日均收益（相对于等权持有）
    if only_20 > 0:
        rets = ser.loc[common_idx].pct_change().dropna()
        idx_20_only = (s20 == 1) & (s50 == 0)
        idx_20_only = idx_20_only.loc[rets.index]
        avg_ret_20 = rets[idx_20_only.values].mean() * 100
        print(f"    MA20独有信号的日均收益: {avg_ret_20:+.4f}% — {'捕获了额外利润' if avg_ret_20 > 0 else '反而亏损'}")

    if only_50 > 0:
        rets = ser.loc[common_idx].pct_change().dropna()
        idx_50_only = (s20 == 0) & (s50 == 1)
        idx_50_only = idx_50_only.loc[rets.index]
        avg_ret_50 = rets[idx_50_only.values].mean() * 100
        print(f"    MA50独有信号的日均收益: {avg_ret_50:+.4f}% — {'错失了机会' if avg_ret_50 > 0 else '正确避免亏损'}")


# ---- 7. MA(20)的换手速度 vs 收益衰减 ----
print("\n" + "=" * 70)
print("  6. 交易频率 vs 单笔利润 — MA周期的影响")
print("=" * 70)

print(f"  {'MA短':<6} {'买入次/年':>10} {'持天(中位)':>11} {'单笔均利%':>10} {'年化%':>8}")
print("  " + "-" * 50)

for ma_s in [10, 20, 30, 50, 75, 100, 150]:
    cfg_t = StrategyConfig()
    cfg_t.ma_short = ma_s
    cfg_t.ma_long = 200
    cfg_t.warmup_days = 200
    res = run_backtest(daily_data, cfg_t, verbose=False)

    buys = [t for t in res.trades if t.action == "BUY"]
    sells = [t for t in res.trades if t.action in ("SELL", "STOP")]
    years = (res.equity_curve.index[-1] - res.equity_curve.index[0]).days / 365.25
    buys_per_year = len(buys) / years if years > 0 else 0
    avg_ret = np.mean([t.ret * 100 for t in sells]) if sells else 0

    # 中位持有天数
    buy_dates_dict = {}
    hold_days = []
    for t in sorted(res.trades, key=lambda x: x.date):
        if t.action == "BUY":
            buy_dates_dict[t.symbol] = t.date
        elif t.symbol in buy_dates_dict:
            hold_days.append((t.date - buy_dates_dict[t.symbol]).days)
            del buy_dates_dict[t.symbol]
    median_hold = np.median(hold_days) if hold_days else 0

    print(f"  {ma_s:<6} {buys_per_year:>10.0f} {median_hold:>11.0f}天 "
          f"{avg_ret:>+9.2f}% {res.annual_return*100:>7.1f}%")


# ---- 8. 总结：超额收益的来源分解 ----
print("\n" + "=" * 70)
print("  7. 超额收益来源分解")
print("=" * 70)

# 等权持有基准
td = result.equity_curve.index
print("  计算基准收益...")
ew_daily_rets = []
prev_prices = {}
for date in td:
    prices = {}
    for name, ser in close.items():
        if date in ser.index:
            px = float(ser.loc[date])
            if not np.isnan(px) and px > 0:
                prices[name] = px
    if prev_prices and prices:
        rets = []
        for name in prices:
            if name in prev_prices and prev_prices[name] > 0:
                rets.append(prices[name] / prev_prices[name] - 1)
        ew_daily_rets.append(np.mean(rets) if rets else 0)
    else:
        ew_daily_rets.append(0)
    prev_prices = prices

ew_daily = pd.Series(ew_daily_rets, index=td[1:])
strat_daily = result.daily_returns.iloc[1:] if len(result.daily_returns) == len(td) else result.daily_returns
common = strat_daily.index.intersection(ew_daily.index)

# 分解
strat_total = np.prod(1 + strat_daily.loc[common]) - 1
ew_total = np.prod(1 + ew_daily.loc[common]) - 1

years = len(common) / 252
strat_ann = (1 + strat_total) ** (1 / years) - 1
ew_ann = (1 + ew_total) ** (1 / years) - 1

print(f"\n  等权持有年化: {ew_ann*100:.1f}%")
print(f"  策略年化:     {strat_ann*100:.1f}%")
print(f"  超额(择时):   {(strat_ann - ew_ann)*100:.1f}%")

# 择时贡献 = 策略选中的行业 vs 所有行业
# 在持仓日，策略收益 vs 等权收益
hold_mask = strat_daily.loc[common] != 0
hold_strat = strat_daily.loc[common][hold_mask].mean() * 252 * 100
hold_ew = ew_daily.loc[common][hold_mask].mean() * 252 * 100
empty_strat = strat_daily.loc[common][~hold_mask].mean() * 252 * 100
empty_ew = ew_daily.loc[common][~hold_mask].mean() * 252 * 100

print(f"\n  持仓日年化: 策略 {hold_strat:.1f}%  vs  等权 {hold_ew:.1f}%")
print(f"  空仓日年化: 策略 {empty_strat:.1f}%  vs  等权 {empty_ew:.1f}%")
print(f"  持仓天数占比: {hold_mask.mean()*100:.1f}%")

# 行业选择效应
print(f"\n  收益分解:")
print(f"    = 持仓日等权收益 + 择时超额 + 行业选择超额")
timing = (hold_mask.mean() * (hold_ew / 100) - ew_ann) * 100  # 粗略
print(f"    择时贡献 ≈ {timing:.1f}%")
selection = (strat_ann - ew_ann) * 100 - timing
print(f"    行业选择 ≈ {((strat_ann - ew_ann)*100 - timing):.1f}%")

print("\n" + "=" * 70)
print("  分析完成")
print("=" * 70)

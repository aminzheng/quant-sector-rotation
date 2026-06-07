"""深度分析最优参数 MA(20,200)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from config import SECTOR_POOL, StrategyConfig
from data_loader import load_all_daily, load_daily
from signals import compute_all_signals
from engine.backtest import run_backtest

# 加载数据
daily_data = load_all_daily(SECTOR_POOL)
bench_df = load_daily("沪深300", "sh.000300")
if not bench_df.empty:
    daily_data["沪深300"] = bench_df

# 最优参数
cfg = StrategyConfig()
cfg.ma_short = 20
cfg.ma_long = 200
cfg.warmup_days = 200

print("=" * 70)
print("  最优参数详细分析: MA(20, 200)")
print("=" * 70)

# 完整回测
result = run_backtest(daily_data, cfg, verbose=True)

# 交易明细分析
buy_trades = [t for t in result.trades if t.action == "BUY"]
sell_trades = [t for t in result.trades if t.action in ("SELL", "STOP")]
stop_trades = [t for t in sell_trades if t.action == "STOP"]

print(f"\n---- 交易统计 ----")
print(f"  总交易次数: {len(result.trades)} (买 {len(buy_trades)}, 卖 {len(sell_trades)})")
print(f"  止损次数: {len(stop_trades)} / {len(sell_trades)} 次卖出 ({len(stop_trades)/max(len(sell_trades),1)*100:.1f}%)")

# 按年统计交易
print(f"\n  {'年份':<6} {'买入':>6} {'卖出':>6} {'止损':>6} {'换手/年':>8}")
print("  " + "-" * 38)
for year in range(2016, 2027):
    buys = sum(1 for t in buy_trades if t.date.year == year)
    sells = sum(1 for t in sell_trades if t.date.year == year)
    stops = sum(1 for t in stop_trades if t.date.year == year)
    print(f"  {year:<6} {buys:>6} {sells:>6} {stops:>6} {buys+sells:>8}")

# 持仓分析: 卖出收益分布
sell_rets = [t.ret * 100 for t in sell_trades]
print(f"\n---- 卖出收益分布 ----")
print(f"  均值: {np.mean(sell_rets):+.2f}%")
print(f"  中位: {np.median(sell_rets):+.2f}%")
print(f"  标准差: {np.std(sell_rets):.2f}%")
print(f"  最大盈利: {max(sell_rets):+.2f}%")
print(f"  最大亏损: {min(sell_rets):+.2f}%")
print(f"  盈利占比: {sum(1 for r in sell_rets if r > 0)/len(sell_rets)*100:.1f}%")

# 分位数
for p in [10, 25, 50, 75, 90]:
    print(f"  P{p}: {np.percentile(sell_rets, p):+.2f}%")

# 持有天数分布
print(f"\n---- 持有天数分布 ----")
# 从交易列表重建持仓期
hold_days_list = []
current_holds = {}
for t in result.trades:
    if t.action == "BUY":
        current_holds[t.symbol] = t.date
    elif t.action in ("SELL", "STOP"):
        if t.symbol in current_holds:
            days = (t.date - current_holds[t.symbol]).days
            hold_days_list.append(days)
            del current_holds[t.symbol]

if hold_days_list:
    print(f"  均值: {np.mean(hold_days_list):.1f} 天")
    print(f"  中位: {np.median(hold_days_list):.1f} 天")
    print(f"  最大: {max(hold_days_list)} 天")
    print(f"  最小: {min(hold_days_list)} 天")
    print(f"  分布: P25={np.percentile(hold_days_list, 25):.0f}d, "
          f"P50={np.percentile(hold_days_list, 50):.0f}d, "
          f"P75={np.percentile(hold_days_list, 75):.0f}d, "
          f"P90={np.percentile(hold_days_list, 90):.0f}d")

# 每年持仓数统计
print(f"\n---- 逐年详细 ----")
eq = result.equity_curve
signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)
close = {name: daily_data[name]['close'] for name in daily_data if 'close' in daily_data[name].columns}

# 每天持仓数
td = eq.index
daily_pos = {}
positions = set()
for date in td:
    if date in pd.DatetimeIndex(list(signals.values())[0].index if signals else []):
        pass  # just use signals
daily_pos_series = []

# 简化: 通过交易重建日持仓数
pos_count = 0
trade_idx = 0
buy_trades_sorted = sorted(buy_trades, key=lambda t: t.date)
sell_trades_sorted = sorted(sell_trades, key=lambda t: t.date)
all_trades_sorted = sorted(result.trades, key=lambda t: t.date)

pos_by_date = {}
current = set()
for t in all_trades_sorted:
    if t.action == "BUY":
        current.add(t.symbol)
    else:
        current.discard(t.symbol)
    pos_by_date[t.date] = len(current)

# 扩展到所有交易日
pos_counts = pd.Series(index=td, dtype=float)
last_count = 0
for date in td:
    if date in pos_by_date:
        last_count = pos_by_date[date]
    pos_counts[date] = last_count

# 沪深300 B&H
bench_close = daily_data["沪深300"]['close']
bench_norm = bench_close / bench_close.loc[eq.index[0]]
bench_norm = bench_norm[eq.index[0]:eq.index[-1]]

strat_norm = eq / eq.iloc[0]

print(f"  {'年份':<6} {'策略%':>9} {'HS300%':>9} {'回撤%':>8} {'平均持仓':>8} "
      f"{'买入':>5} {'卖出':>5}")
print("  " + "-" * 65)

for year in range(2016, 2027):
    mask_s = strat_norm.index.year == year
    mask_b = bench_norm.index.year == year
    strat_y = strat_norm[mask_s]
    bench_y = bench_norm[mask_b]

    strat_r = (strat_y.iloc[-1]/strat_y.iloc[0] - 1)*100 if len(strat_y) >= 2 else 0
    bench_r = (bench_y.iloc[-1]/bench_y.iloc[0] - 1)*100 if len(bench_y) >= 2 else 0
    dd_y = (strat_y / strat_y.expanding().max() - 1).min() * 100
    avg_pos = pos_counts[mask_s].mean() if mask_s.sum() > 0 else 0
    buys = sum(1 for t in buy_trades if t.date.year == year)
    sells = sum(1 for t in sell_trades if t.date.year == year)

    print(f"  {year:<6} {strat_r:>+8.1f}% {bench_r:>+8.1f}% {dd_y:>7.1f}% {avg_pos:>7.1f}  "
          f"{buys:>5} {sells:>5}")

# 权益曲线关键节点
print(f"\n---- 权益曲线里程碑 ----")
for year in range(2016, 2027):
    y_end = f"{year}-12-31"
    if y_end in eq.index:
        val = eq.loc[y_end] / eq.iloc[0]
        print(f"  {year}末: ×{val:.1f}")
    else:
        # 找该年最后一个交易日
        y_data = eq[eq.index.year == year]
        if len(y_data) > 0:
            val = y_data.iloc[-1] / eq.iloc[0]
            print(f"  {year}末: ×{val:.1f} (最后: {str(y_data.index[-1])[:10]})")

# 与默认参数对比
print(f"\n---- 与默认参数 MA(50,200) 对比 ----")
cfg_default = StrategyConfig()
cfg_default.ma_short = 50
cfg_default.ma_long = 200
result_default = run_backtest(daily_data, cfg_default, verbose=False)

print(f"  {'指标':<20} {'MA(20,200)':>15} {'MA(50,200)':>15} {'差异':>15}")
print("  " + "-" * 68)
metrics = [
    ("累计收益%", "total_return", lambda x: f"{x*100:+.1f}%"),
    ("年化收益%", "annual_return", lambda x: f"{x*100:.1f}%"),
    ("最大回撤%", "max_drawdown", lambda x: f"{x*100:.1f}%"),
    ("Sharpe", "sharpe_ratio", lambda x: f"{x:.2f}"),
    ("Calmar", "calmar_ratio", lambda x: f"{x:.2f}"),
    ("总交易次数", "total_trades", lambda x: f"{x}"),
]
for name, attr, fmt in metrics:
    v1 = getattr(result, attr)
    v2 = getattr(result_default, attr)
    if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
        diff = v1 - v2
        diff_str = f"{diff:+.2f}" if isinstance(v1, float) else f"{diff:+d}"
    else:
        diff_str = "-"
    print(f"  {name:<20} {fmt(v1):>15} {fmt(v2):>15} {diff_str:>15}")

# 每月收益分布
print(f"\n---- 月度收益统计 ----")
monthly = strat_norm.resample('M').last().pct_change().dropna() * 100
print(f"  月胜率: {(monthly > 0).mean()*100:.1f}%")
print(f"  月均收益: {monthly.mean():+.2f}%")
print(f"  月标准差: {monthly.std():.2f}%")
print(f"  最大月收益: {monthly.max():+.2f}%")
print(f"  最大月亏损: {monthly.min():+.2f}%")
# 连续盈利/亏损月
pos_streak = neg_streak = max_pos = max_neg = 0
for m in monthly:
    if m > 0:
        pos_streak += 1
        neg_streak = 0
        max_pos = max(max_pos, pos_streak)
    else:
        neg_streak += 1
        pos_streak = 0
        max_neg = max(max_neg, neg_streak)
print(f"  最长连续盈利月: {max_pos}")
print(f"  最长连续亏损月: {max_neg}")

print("\n" + "=" * 70)
print("  分析完成")
print("=" * 70)

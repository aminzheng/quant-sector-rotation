"""
策略有效性验证 — 优化版（预加载数据，避免重复I/O）
"""

import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SECTOR_POOL, StrategyConfig
from data_loader import load_all_daily, load_daily
from signals import compute_all_signals, compute_trend_signal
from engine.backtest import run_backtest
from engine.metrics import calc_metrics

print("预加载数据...")
t0 = time.time()
daily_data = load_all_daily(SECTOR_POOL)
# 单独加载沪深300基准
bench_df = load_daily("沪深300", "sh.000300")
if not bench_df.empty:
    daily_data["沪深300"] = bench_df
close = {name: daily_data[name]['close'] for name in daily_data
         if 'close' in daily_data[name].columns}
print(f"  加载 {len(daily_data)} 个指数, 耗时 {time.time()-t0:.1f}s")

cfg = StrategyConfig()

# 预计算信号
print("预计算默认参数信号...")
t0 = time.time()
default_signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)
print(f"  耗时 {time.time()-t0:.1f}s")

# 获取交易日历
if cfg.benchmark in daily_data:
    td_full = daily_data[cfg.benchmark].index
else:
    td_full = list(daily_data.values())[0].index
td = td_full[td_full >= pd.Timestamp("2015-01-01")]


# ============================================================
# 4. 参数敏感性（快速版 — 预加载数据，只变MA参数）
# ============================================================
print("\n" + "=" * 70)
print("  4. 参数敏感性 — 不同MA组合（快速版）")
print("=" * 70)

ma_combos = [
    (20, 100), (20, 200), (50, 100), (50, 200),
    (50, 250), (100, 200), (100, 250), (150, 300),
]

def fast_backtest(signals_dict, close_dict, td, cfg, max_positions=36):
    """快速回测：给定预计算的信号，走一遍逐日循环。"""
    positions = {}
    equity = cfg.initial_capital
    prev_date = td[0]
    daily_rets = []

    for date in td[1:]:
        # 出场
        for name, entry_px in list(positions.items()):
            if name not in signals_dict:
                continue
            sig = signals_dict[name]
            if date not in sig.index:
                continue
            curr_px = close_dict[name].loc[date] if date in close_dict[name].index else None
            if curr_px is None or np.isnan(curr_px):
                continue
            if sig.loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                del positions[name]

        # 入场
        for name in close_dict:
            if name in positions:
                continue
            if name not in signals_dict:
                continue
            sig = signals_dict[name]
            if date not in sig.index:
                continue
            if sig.loc[date] == 1:
                curr_px = close_dict[name].loc[date] if date in close_dict[name].index else None
                if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                    positions[name] = curr_px

        # 日收益
        rets = []
        for name in positions:
            if prev_date in close_dict[name].index and date in close_dict[name].index:
                p_prev = close_dict[name].loc[prev_date]
                p_curr = close_dict[name].loc[date]
                if p_prev > 0 and not np.isnan(p_prev) and not np.isnan(p_curr):
                    rets.append(p_curr / p_prev - 1)
        daily_ret = float(np.mean(rets)) if rets else 0.0
        equity *= (1 + daily_ret)
        daily_rets.append(daily_ret)
        prev_date = date

    dr = pd.Series(daily_rets)
    total_ret = equity / cfg.initial_capital - 1
    years = len(dr) / 252
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    ann_vol = dr.std() * np.sqrt(252) if len(dr) > 1 else 0
    sharpe = (ann_ret - 0.025) / ann_vol if ann_vol > 0 else 0

    # 回撤需要equity curve
    eq = pd.Series([cfg.initial_capital], dtype=float)
    eq_vals = [cfg.initial_capital]
    e = cfg.initial_capital
    for r in daily_rets:
        e *= (1 + r)
        eq_vals.append(e)
    eq = pd.Series(eq_vals)
    dd = (eq - eq.expanding().max()) / eq.expanding().max()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 0.001 else 0

    return {"total_return": total_ret, "annual_return": ann_ret,
            "max_drawdown": max_dd, "sharpe": sharpe, "calmar": calmar}

print(f"  {'MA短':<6} {'MA长':<6} {'累计%':>10} {'年化%':>8} {'回撤%':>8} {'Sharpe':>7} {'Calmar':>7} {'耗时s':>7}")
print("  " + "-" * 65)

for ma_s, ma_l in ma_combos:
    t1 = time.time()
    # 预计算信号（这是最耗时的部分）
    sigs = compute_all_signals(daily_data, ma_s, ma_l, cfg.mom_days)
    m = fast_backtest(sigs, close, td, cfg)
    elapsed = time.time() - t1
    print(f"  {ma_s:<6} {ma_l:<6} {m['total_return']*100:>+9.1f}% {m['annual_return']*100:>7.1f}% "
          f"{m['max_drawdown']*100:>7.1f}% {m['sharpe']:>6.2f} {m['calmar']:>6.2f} {elapsed:>6.1f}s")


# ============================================================
# 5. 基准对比 + 逐年分解
# ============================================================
print("\n" + "=" * 70)
print("  5. 策略 vs 等权持有 vs 沪深300（逐年）")
print("=" * 70)

# 跑完整回测获取结果
result = run_backtest(daily_data, cfg, verbose=False)
strat_eq = result.equity_curve

# 沪深300 B&H
benchmark_name = cfg.benchmark
bench_close = daily_data[benchmark_name]['close']
bench_norm = bench_close / bench_close.loc[strat_eq.index[0]]
bench_norm = bench_norm[strat_eq.index[0]:strat_eq.index[-1]]

# 等权B&H所有行业
print("  计算等权持有曲线...")
t0 = time.time()
# 用向量化方法: 每天所有可用行业的平均收益
# 构造一个 returns 矩阵
all_dates = strat_eq.index
# 先用一个简单方法: 取每个行业的日收益, 求均值
ew_curve = [cfg.initial_capital]
prev_prices = {}
for date in all_dates:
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
        daily_ret = np.mean(rets) if rets else 0.0
    else:
        daily_ret = 0.0
    ew_curve.append(ew_curve[-1] * (1 + daily_ret))
    prev_prices = prices
print(f"  耗时 {time.time()-t0:.1f}s")

ew_eq = pd.Series(ew_curve[1:], index=all_dates)

# 归一化
strat_norm = strat_eq / strat_eq.iloc[0]
ew_norm = ew_eq / ew_eq.iloc[0] if ew_eq.iloc[0] > 0 else ew_eq

print(f"\n  {'年份':<6} {'策略%':>10} {'等权持有%':>10} {'沪深300%':>10} {'超额(vs等权)%':>15} {'策略回撤%':>10} {'等权回撤%':>10}")
print("  " + "-" * 85)

for year in range(2016, 2027):
    y_str = str(year)
    mask_s = strat_norm.index.year == year
    mask_e = ew_norm.index.year == year
    mask_b = bench_norm.index.year == year

    strat_y = strat_norm[mask_s]
    ew_y = ew_norm[mask_e]
    bench_y = bench_norm[mask_b]

    if len(strat_y) >= 2:
        strat_r = (strat_y.iloc[-1] / strat_y.iloc[0] - 1) * 100
        ew_r = (ew_y.iloc[-1] / ew_y.iloc[0] - 1) * 100 if len(ew_y) >= 2 else 0
        bench_r = (bench_y.iloc[-1] / bench_y.iloc[0] - 1) * 100 if len(bench_y) >= 2 else 0
        excess = strat_r - ew_r
        # 年内回撤
        strat_dd = (strat_y / strat_y.expanding().max() - 1).min() * 100
        ew_dd = (ew_y / ew_y.expanding().max() - 1).min() * 100 if len(ew_y) >= 2 else 0
        print(f"  {y_str:<6} {strat_r:>+9.1f}% {ew_r:>+9.1f}% {bench_r:>+9.1f}% {excess:>+14.1f}% {strat_dd:>+9.1f}% {ew_dd:>+9.1f}%")


# ============================================================
# 6. 关键发现：信号择时效果分析
# ============================================================
print("\n" + "=" * 70)
print("  6. 信号择时效果 — 持仓期间 vs 空仓期间的平均收益")
print("=" * 70)

# 对每个行业，计算持仓期间和空仓期间的日均收益
rows = []
for name in sorted(close.keys()):
    ser = close[name]
    if name not in default_signals:
        continue
    sig = default_signals[name]
    common_dates = ser.index.intersection(sig.index).intersection(td)

    if len(common_dates) < 100:
        continue

    rets = ser.loc[common_dates].pct_change().dropna()
    sig_aligned = sig.loc[common_dates[1:]]

    hold_rets = rets[sig_aligned.values == 1]
    empty_rets = rets[sig_aligned.values == 0]

    hold_daily = hold_rets.mean() * 100 if len(hold_rets) > 0 else 0
    empty_daily = empty_rets.mean() * 100 if len(empty_rets) > 0 else 0
    diff = hold_daily - empty_daily

    rows.append({
        "行业": name,
        "持仓日均%": round(hold_daily, 4),
        "空仓日均%": round(empty_daily, 4),
        "差值%": round(diff, 4),
        "持仓天数": len(hold_rets),
        "空仓天数": len(empty_rets),
    })

df = pd.DataFrame(rows)
df = df.sort_values("差值%", ascending=False)

print(f"  {'行业':<12} {'持仓日均%':>10} {'空仓日均%':>10} {'差值%':>10}  {'信号有效?'}")
print("  " + "-" * 55)
for _, r in df.iterrows():
    effective = "✅ 有效" if r["差值%"] > 0.01 else ("⚠ 微弱" if r["差值%"] > 0 else "❌ 无效")
    print(f"  {r['行业']:<12} {r['持仓日均%']:>+9.4f}% {r['空仓日均%']:>+9.4f}% {r['差值%']:>+9.4f}%  {effective}")

n_effective = (df["差值%"] > 0.01).sum()
n_total = len(df)
print(f"\n  有效择时: {n_effective}/{n_total} ({n_effective/n_total*100:.0f}%)")
print(f"  持仓日均均值: {df['持仓日均%'].mean():+.4f}%")
print(f"  空仓日均均值: {df['空仓日均%'].mean():+.4f}%")
print(f"  平均差值: {df['差值%'].mean():+.4f}%")


# ============================================================
# 7. 总持仓数与市场状态
# ============================================================
print("\n" + "=" * 70)
print("  7. 持仓数 vs 市场状态")
print("=" * 70)

# 每天统计信号=1的行业数
daily_signal_count = pd.Series(index=td, dtype=int)
for date in td:
    cnt = 0
    for name, sig in default_signals.items():
        if date in sig.index and sig.loc[date] == 1:
            cnt += 1
    daily_signal_count[date] = cnt

# 沪深300 60日收益（市场状态代理）
bench_60d_ret = bench_close.pct_change(60)

# 逐年统计
print(f"\n  {'年份':<6} {'平均信号数':>10} {'沪深300收益%':>12} {'相关性':>8}")
print("  " + "-" * 42)
for year in range(2016, 2027):
    mask = daily_signal_count.index.year == year
    avg_sig = daily_signal_count[mask].mean()
    hs300_ret = bench_norm[mask]
    hs300_yr = (hs300_ret.iloc[-1] / hs300_ret.iloc[0] - 1) * 100 if len(hs300_ret) >= 2 else 0
    # 年内日信号数与沪深300日收益的相关性
    common = daily_signal_count[mask].index.intersection(bench_60d_ret.dropna().index)
    if len(common) > 20:
        corr = daily_signal_count[common].corr(bench_60d_ret[common])
    else:
        corr = 0
    print(f"  {year:<6} {avg_sig:>9.1f} {hs300_yr:>+11.1f}% {corr:>+7.3f}")


# ============================================================
# 8. 最差情景分析
# ============================================================
print("\n" + "=" * 70)
print("  8. 最差回撤期间分析")
print("=" * 70)

# 找最大回撤区间
eq = result.equity_curve
dd = (eq - eq.expanding().max()) / eq.expanding().max()
max_dd_end = dd.idxmin()
# 找回撤起点: max_dd_end 之前的最高点
peak = eq.loc[:max_dd_end].idxmax()

print(f"  最大回撤: {dd.min()*100:.2f}%")
print(f"  回撤区间: {str(peak)[:10]} → {str(max_dd_end)[:10]}")
print(f"  持续天数: {(max_dd_end - peak).days}")

# 回撤期间的持仓数
dd_period = daily_signal_count[peak:max_dd_end]
print(f"  回撤期间平均持仓: {dd_period.mean():.1f} 只")

# 回撤期间的行业表现
print(f"\n  回撤期间各行业表现:")
for name in sorted(close.keys()):
    ser = close[name]
    if peak in ser.index and max_dd_end in ser.index:
        px_start = float(ser.loc[peak])
        px_end = float(ser.loc[max_dd_end])
        if not np.isnan(px_start) and not np.isnan(px_end) and px_start > 0:
            ret = (px_end / px_start - 1) * 100
            if abs(ret) > 5:
                print(f"    {name:<14} {ret:>+8.2f}%")


# ============================================================
# 9. 快速随机化检验（20次 — 看大致分布）
# ============================================================
print("\n" + "=" * 70)
print("  9. 快速随机化检验（20次抽样）")
print("=" * 70)

np.random.seed(42)

# 随机打乱每个行业的信号
real_m = fast_backtest(default_signals, close, td, cfg)
print(f"  真实策略: 累计 {real_m['total_return']*100:.1f}%, "
      f"年化 {real_m['annual_return']*100:.1f}%, "
      f"Sharpe {real_m['sharpe']:.2f}, "
      f"Calmar {real_m['calmar']:.2f}")

random_rets = []
for trial in range(20):
    shuffled = {}
    for name, sig in default_signals.items():
        vals = sig.values.copy()
        np.random.shuffle(vals)
        shuffled[name] = pd.Series(vals, index=sig.index)
    m = fast_backtest(shuffled, close, td, cfg)
    random_rets.append(m['total_return'])
    print(f"    随机{trial+1:2d}: 累计 {m['total_return']*100:+.1f}%, "
          f"Sharpe {m['sharpe']:.2f}")

random_rets = np.array(random_rets)
print(f"\n  随机均值: {random_rets.mean()*100:.1f}% ± {random_rets.std()*100:.1f}%")
print(f"  真实值在随机分布中的 z-score: {(real_m['total_return'] - random_rets.mean()) / random_rets.std():.1f}")
print(f"  （z-score > 2 通常认为统计显著）")

print("\n" + "=" * 70)
print("  分析完成")
print("=" * 70)

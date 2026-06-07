"""
策略有效性验证 — 多角度数据分析。
逐一排查：数据偏差、信号行为、行业贡献、参数敏感性、随机化检验。
"""

import os, sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Dict

# 确保可以导入项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import SECTOR_POOL, StrategyConfig
from data_loader import load_all_daily
from signals import compute_all_signals
from engine.backtest import run_backtest
from engine.metrics import calc_metrics

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output_sector', 'analysis')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. 数据质量与时间线分析
# ============================================================
def analyze_data_timeline():
    """分析每个指数的数据起止日期，看是否有生存偏差。"""
    print("\n" + "=" * 70)
    print("  1. 数据时间线分析 — 检查 survivorship bias")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()

    rows = []
    for etf in SECTOR_POOL:
        if etf.name in daily_data:
            df = daily_data[etf.name]
            n_days = len(df)
            start = str(df.index[0])[:10]
            end = str(df.index[-1])[:10]
            # warmup 后实际可交易的天数
            tradeable_start_idx = max(0, cfg.warmup_days)
            tradeable_days = max(0, n_days - cfg.warmup_days)
            tradeable_start = str(df.index[tradeable_start_idx])[:10] if tradeable_days > 0 else "N/A"
            rows.append({
                "行业": etf.name,
                "指数代码": etf.index_code,
                "数据起始": start,
                "数据截止": end,
                "总天数": n_days,
                "可交易起始": tradeable_start,
                "可交易天数": tradeable_days,
            })
        else:
            rows.append({
                "行业": etf.name,
                "指数代码": etf.index_code,
                "数据起始": "无数据",
                "数据截止": "无数据",
                "总天数": 0,
                "可交易起始": "N/A",
                "可交易天数": 0,
            })

    df = pd.DataFrame(rows)
    df = df.sort_values("可交易天数")
    print(df.to_string(index=False))
    print(f"\n  ⚠ 可交易天数 < 500: {len(df[df['可交易天数'] < 500])} 只")
    print(f"  ⚠ 可交易天数 < 1000: {len(df[df['可交易天数'] < 1000])} 只")
    return df


# ============================================================
# 2. 信号行为分析
# ============================================================
def analyze_signal_behavior():
    """分析每个行业的信号持续时间和切换频率。"""
    print("\n" + "=" * 70)
    print("  2. 信号行为分析 — 持仓时间、切换频率")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()
    signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)

    rows = []
    for name, sig in sorted(signals.items()):
        sig_vals = sig.values
        total_days = len(sig_vals)
        signal_days = int(sig_vals.sum())
        signal_pct = signal_days / total_days * 100 if total_days > 0 else 0

        # 计算连续持仓段
        in_position = False
        hold_segments = []
        current_len = 0
        for v in sig_vals:
            if v == 1:
                if not in_position:
                    in_position = True
                    current_len = 1
                else:
                    current_len += 1
            else:
                if in_position:
                    hold_segments.append(current_len)
                    in_position = False

        if in_position:
            hold_segments.append(current_len)

        avg_hold = np.mean(hold_segments) if hold_segments else 0
        median_hold = np.median(hold_segments) if hold_segments else 0
        max_hold = max(hold_segments) if hold_segments else 0
        n_switches = len(hold_segments)

        rows.append({
            "行业": name,
            "总交易日": total_days,
            "信号=1天数": signal_days,
            "持仓占比%": round(signal_pct, 1),
            "切换次数": n_switches,
            "平均持仓天": round(avg_hold, 1),
            "中位持仓天": round(median_hold, 1),
            "最长持仓天": max_hold,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("持仓占比%", ascending=False)
    print(df.to_string(index=False))
    print(f"\n  平均持仓占比: {df['持仓占比%'].mean():.1f}%")
    print(f"  平均每次持仓天数: {df['平均持仓天'].mean():.1f} 天")
    return df


# ============================================================
# 3. 行业收益贡献分解
# ============================================================
def analyze_sector_contribution():
    """按行业拆解收益贡献 — 看哪些行业是主要利润来源。"""
    print("\n" + "=" * 70)
    print("  3. 行业收益贡献 — 谁是主要利润来源？")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()
    signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)

    # 获取回测日期范围
    close = {name: daily_data[name]['close'] for name in daily_data
             if 'close' in daily_data[name].columns}

    # 使用沪深300日期
    benchmark_name = cfg.benchmark
    if benchmark_name in daily_data:
        td = daily_data[benchmark_name].index
    else:
        td = list(daily_data.values())[0].index
    td = td[td >= pd.Timestamp("2015-01-01")]

    # 逐日模拟，但这次记录每个行业的收益
    sector_pnl = {}  # name -> cumulative return
    sector_days_in_market = {}  # name -> days held
    sector_trades = {}  # name -> trade count

    positions = {}
    for name in close:
        sector_pnl[name] = 0.0
        sector_days_in_market[name] = 0
        sector_trades[name] = 0

    prev_date = None
    for date in td:
        if prev_date is None:
            prev_date = date
            continue

        # 出场检查
        for name, entry_px in list(positions.items()):
            if name not in signals or date not in signals[name].index:
                continue
            curr_px = close[name].loc[date] if date in close[name].index else None
            if curr_px is None or np.isnan(curr_px):
                continue
            if signals[name].loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                hold_ret = curr_px / entry_px - 1
                sector_pnl[name] += hold_ret
                sector_trades[name] += 1
                del positions[name]

        # 入场检查
        for name in close:
            if name in positions:
                continue
            if name not in signals or date not in signals[name].index:
                continue
            if signals[name].loc[date] == 1:
                curr_px = close[name].loc[date] if date in close[name].index else None
                if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                    positions[name] = curr_px

        # 记录持仓天数
        for name in positions:
            sector_days_in_market[name] += 1

        prev_date = date

    rows = []
    for name in sorted(sector_pnl.keys()):
        rows.append({
            "行业": name,
            "累计收益%": round(sector_pnl[name] * 100, 1),
            "持仓天数": sector_days_in_market[name],
            "交易次数": sector_trades[name],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("累计收益%", ascending=False)

    total_pnl = df["累计收益%"].sum()
    df["收益占比%"] = (df["累计收益%"] / total_pnl * 100).round(1) if abs(total_pnl) > 0.001 else 0

    print(df.to_string(index=False))
    print(f"\n  行业累计收益合计: {total_pnl:.1f}%")
    print(f"  盈利行业: {len(df[df['累计收益%'] > 0])} / {len(df)}")
    print(f"  前5行业贡献: {df['收益占比%'].iloc[:5].sum():.1f}%")
    return df


# ============================================================
# 4. 参数敏感性分析
# ============================================================
def analyze_parameter_sensitivity():
    """网格搜索 MA 参数，看结果稳定性。"""
    print("\n" + "=" * 70)
    print("  4. 参数敏感性 — 不同MA组合的表现")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)

    ma_combos = [
        (20, 100), (20, 150), (20, 200),
        (50, 100), (50, 150), (50, 200),  # 默认
        (50, 250),
        (100, 200), (100, 250), (100, 300),
        (150, 250), (150, 300),
    ]

    rows = []
    for ma_s, ma_l in ma_combos:
        cfg = StrategyConfig()
        cfg.ma_short = ma_s
        cfg.ma_long = ma_l
        cfg.warmup_days = ma_l  # warmup 匹配最长的MA

        try:
            result = run_backtest(daily_data, cfg, verbose=False)
            rows.append({
                "MA短": ma_s,
                "MA长": ma_l,
                "累计收益%": round(result.total_return * 100, 1),
                "年化收益%": round(result.annual_return * 100, 1),
                "最大回撤%": round(result.max_drawdown * 100, 1),
                "Sharpe": round(result.sharpe_ratio, 2),
                "Calmar": round(result.calmar_ratio, 2),
                "交易次数": result.total_trades,
            })
        except Exception as e:
            rows.append({
                "MA短": ma_s, "MA长": ma_l,
                "累计收益%": f"ERROR: {e}",
                "年化收益%": "", "最大回撤%": "", "Sharpe": "", "Calmar": "", "交易次数": "",
            })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    # 统计稳定性
    numeric = df[df["年化收益%"] != ""]
    if len(numeric) > 1:
        returns = numeric["年化收益%"].astype(float)
        print(f"\n  年化收益范围: {returns.min():.1f}% ~ {returns.max():.1f}%")
        print(f"  年化收益均值: {returns.mean():.1f}% ± {returns.std():.1f}%")
        drawdowns = numeric["最大回撤%"].astype(float)
        print(f"  回撤范围: {drawdowns.min():.1f}% ~ {drawdowns.max():.1f}%")

    return df


# ============================================================
# 5. 基准对比
# ============================================================
def analyze_vs_benchmark():
    """对比策略 vs 等权持有 vs 沪深300 buy-and-hold。"""
    print("\n" + "=" * 70)
    print("  5. 基准对比 — 策略 vs 等权持有 vs 沪深300")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()

    # 策略回测
    result = run_backtest(daily_data, cfg, verbose=False)
    strat_eq = result.equity_curve

    # 沪深300 buy-and-hold
    if cfg.benchmark in daily_data:
        bench_close = daily_data[cfg.benchmark]['close']
        bench_ret = bench_close / bench_close.iloc[0]
        bench_ret = bench_ret[strat_eq.index[0]:strat_eq.index[-1]]
    else:
        bench_ret = None

    # 等权持有所有36个行业
    close = {name: daily_data[name]['close'] for name in daily_data
             if 'close' in daily_data[name].columns}
    # 只在所有行业都有数据的日期上计算
    all_dates = strat_eq.index
    daily_ew_rets = []
    prev_prices = None
    for date in all_dates:
        prices = {}
        for name, ser in close.items():
            if date in ser.index:
                px = ser.loc[date]
                if not np.isnan(px) and px > 0:
                    prices[name] = px
        if prev_prices and prices:
            rets = []
            for name in prices:
                if name in prev_prices and prev_prices[name] > 0:
                    rets.append(prices[name] / prev_prices[name] - 1)
            if rets:
                daily_ew_rets.append(np.mean(rets))
            else:
                daily_ew_rets.append(0.0)
        else:
            daily_ew_rets.append(0.0)
        prev_prices = prices

    ew_eq = 1.0
    ew_curve = [ew_eq]
    for r in daily_ew_rets:
        ew_eq *= (1 + r)
        ew_curve.append(ew_eq)
    ew_curve = pd.Series(ew_curve[1:], index=all_dates)

    # 统一从策略起始日开始
    start = strat_eq.index[0]
    strat_norm = strat_eq / strat_eq.iloc[0]
    ew_norm = ew_curve / ew_curve.iloc[0] if ew_curve.iloc[0] > 0 else ew_curve

    # 逐年比较
    print(f"\n  {'年份':<6} {'策略%':>10} {'等权持有%':>10} {'沪深300%':>10} {'超额(对等权)%':>14}")
    print("  " + "-" * 55)

    for year in range(2016, 2027):
        y_str = str(year)
        strat_y = strat_norm[strat_norm.index.year == year]
        ew_y = ew_norm[ew_norm.index.year == year]
        if bench_ret is not None:
            bench_y = bench_ret[bench_ret.index.year == year]
        else:
            bench_y = pd.Series(dtype=float)

        if len(strat_y) >= 2:
            strat_r = (strat_y.iloc[-1] / strat_y.iloc[0] - 1) * 100
            ew_r = (ew_y.iloc[-1] / ew_y.iloc[0] - 1) * 100 if len(ew_y) >= 2 else 0
            bench_r = (bench_y.iloc[-1] / bench_y.iloc[0] - 1) * 100 if len(bench_y) >= 2 else 0
            excess = strat_r - ew_r
            print(f"  {y_str:<6} {strat_r:>+9.1f}% {ew_r:>+9.1f}% {bench_r:>+9.1f}% {excess:>+13.1f}%")

    # 整体统计
    years = (strat_norm.index[-1] - strat_norm.index[0]).days / 365.25
    strat_total = (strat_norm.iloc[-1] - 1) * 100
    ew_total = (ew_norm.iloc[-1] - 1) * 100
    bench_total = (bench_ret.iloc[-1] - 1) * 100 if bench_ret is not None else 0

    print(f"\n  策略累计: {strat_total:+.1f}%  (年化 {((1+strat_total/100)**(1/years)-1)*100:.1f}%)")
    print(f"  等权持有: {ew_total:+.1f}%  (年化 {((1+ew_total/100)**(1/years)-1)*100:.1f}%)")
    print(f"  沪深300:  {bench_total:+.1f}%  (年化 {((1+bench_total/100)**(1/years)-1)*100:.1f}%)")

    # 等权持有的回撤
    ew_dd = (ew_norm - ew_norm.expanding().max()) / ew_norm.expanding().max()
    print(f"  等权持有最大回撤: {ew_dd.min()*100:.1f}%  vs  策略最大回撤: {result.max_drawdown*100:.1f}%")

    return {"策略": strat_norm, "等权持有": ew_norm, "沪深300": bench_ret}


# ============================================================
# 6. 随机化检验 — 统计显著性
# ============================================================
def analyze_randomization(n_trials: int = 200):
    """随机打乱信号时间顺序，检验策略是否显著优于随机。"""
    print("\n" + "=" * 70)
    print(f"  6. 随机化检验 — {n_trials} 次随机打乱信号")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()
    signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)

    # 获取基准日期
    if cfg.benchmark in daily_data:
        td = daily_data[cfg.benchmark].index
    else:
        td = list(daily_data.values())[0].index
    td = td[td >= pd.Timestamp("2015-01-01")]

    close = {name: daily_data[name]['close'] for name in daily_data
             if 'close' in daily_data[name].columns}

    # 先跑一次真实回测
    real_result = run_backtest(daily_data, cfg, verbose=False)
    real_return = real_result.total_return
    real_sharpe = real_result.sharpe_ratio
    real_calmar = real_result.calmar_ratio

    print(f"  真实策略: 累计 {real_return*100:.1f}%, Sharpe {real_sharpe:.2f}, Calmar {real_calmar:.2f}")

    # 随机化: 对每个行业的信号序列随机打乱
    import random
    random.seed(42)
    np.random.seed(42)

    random_returns = []
    random_sharpes = []
    random_calmars = []

    # 简化版随机回测: 不使用完整的 run_backtest (太慢)，用简化循环
    for trial in range(n_trials):
        # 为每个行业随机打乱信号
        shuffled_signals = {}
        for name, sig in signals.items():
            vals = sig.values.copy()
            np.random.shuffle(vals)
            shuffled_signals[name] = pd.Series(vals, index=sig.index)

        # 简化逐日模拟
        equity = cfg.initial_capital
        positions = {}
        equity_curve = [equity]
        daily_rets_list = []

        prev_date = None
        for date in td:
            if prev_date is None:
                prev_date = date
                continue

            # 出场
            for name, entry_px in list(positions.items()):
                if name not in shuffled_signals or date not in shuffled_signals[name].index:
                    continue
                curr_px = close[name].loc[date] if name in close and date in close[name].index else None
                if curr_px is None or np.isnan(curr_px):
                    continue
                if shuffled_signals[name].loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                    del positions[name]

            # 入场
            for name in close:
                if name in positions:
                    continue
                if name not in shuffled_signals or date not in shuffled_signals[name].index:
                    continue
                if shuffled_signals[name].loc[date] == 1:
                    curr_px = close[name].loc[date] if date in close[name].index else None
                    if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                        positions[name] = curr_px

            # 日收益
            daily_ret = 0.0
            if positions:
                rets = []
                for name in positions:
                    if prev_date in close[name].index and date in close[name].index:
                        p_prev = close[name].loc[prev_date]
                        p_curr = close[name].loc[date]
                        if p_prev > 0 and not np.isnan(p_prev) and not np.isnan(p_curr):
                            rets.append(p_curr / p_prev - 1)
                if rets:
                    daily_ret = float(np.mean(rets))
            equity *= (1 + daily_ret)
            equity_curve.append(equity)
            daily_rets_list.append(daily_ret)
            prev_date = date

        eq = pd.Series(equity_curve)
        dr = pd.Series(daily_rets_list)
        total_ret = eq.iloc[-1] / eq.iloc[0] - 1
        years = len(dr) / 252
        ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
        ann_vol = dr.std() * np.sqrt(252) if len(dr) > 1 else 0
        sharpe = (ann_ret - 0.025) / ann_vol if ann_vol > 0 else 0
        dd = (eq - eq.expanding().max()) / eq.expanding().max()
        max_dd = dd.min()
        calmar = ann_ret / abs(max_dd) if abs(max_dd) > 0.001 else 0

        random_returns.append(total_ret)
        random_sharpes.append(sharpe)
        random_calmars.append(calmar)

        if (trial + 1) % 50 == 0:
            print(f"    已完成 {trial + 1}/{n_trials}...")

    random_returns = np.array(random_returns)
    random_sharpes = np.array(random_sharpes)
    random_calmars = np.array(random_calmars)

    # 统计
    print(f"\n  随机化结果 (N={n_trials}):")
    print(f"    累计收益: 均值 {random_returns.mean()*100:.1f}%, "
          f"中位 {np.median(random_returns)*100:.1f}%, "
          f"std {random_returns.std()*100:.1f}%")
    print(f"    Sharpe:   均值 {random_sharpes.mean():.2f}, "
          f"中位 {np.median(random_sharpes):.2f}, "
          f"std {random_sharpes.std():.2f}")
    print(f"    Calmar:   均值 {random_calmars.mean():.2f}, "
          f"中位 {np.median(random_calmars):.2f}")

    # 真实值在随机分布中的排名
    p_return = (random_returns >= real_return).mean()
    p_sharpe = (random_sharpes >= real_sharpe).mean()
    p_calmar = (random_calmars >= real_calmar).mean()

    print(f"\n  显著性检验 (真实值在随机分布中的百分位):")
    print(f"    累计收益 p={p_return:.4f}  ({'显著!' if p_return < 0.05 else '不显著'})")
    print(f"    Sharpe   p={p_sharpe:.4f}  ({'显著!' if p_sharpe < 0.05 else '不显著'})")
    print(f"    Calmar   p={p_calmar:.4f}  ({'显著!' if p_calmar < 0.05 else '不显著'})")

    return {
        "real_return": real_return, "random_returns": random_returns,
        "real_sharpe": real_sharpe, "random_sharpes": random_sharpes,
        "p_return": p_return, "p_sharpe": p_sharpe, "p_calmar": p_calmar,
    }


# ============================================================
# 7. 交易成本影响
# ============================================================
def analyze_transaction_costs():
    """估算加入交易成本后的真实收益。"""
    print("\n" + "=" * 70)
    print("  7. 交易成本分析")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()
    result = run_backtest(daily_data, cfg, verbose=False)

    buy_trades = [t for t in result.trades if t.action == "BUY"]
    sell_trades = [t for t in result.trades if t.action in ("SELL", "STOP")]

    total_trades = len(buy_trades) + len(sell_trades)
    years = (result.equity_curve.index[-1] - result.equity_curve.index[0]).days / 365.25
    avg_trades_per_year = total_trades / years if years > 0 else 0

    print(f"  总交易次数: {total_trades} (买 {len(buy_trades)}, 卖 {len(sell_trades)})")
    print(f"  年均交易: {avg_trades_per_year:.1f} 次")
    print(f"  回测年数: {years:.1f} 年")

    # 不同费率下的收益衰减
    print(f"\n  {'费率':<12} {'年化收益':>10} {'衰减':>10}")
    print("  " + "-" * 35)

    base_ann = result.annual_return

    for cost_rate in [0.0005, 0.001, 0.002, 0.003, 0.005]:
        # 简化估算: 每次交易扣除 cost_rate * 2 (买+卖都要付)
        # 假设每次交易占总资金的 1/N，N = 平均持仓数
        avg_positions = len([t for t in result.trades if t.action == "BUY"]) / years / avg_trades_per_year * 7.5
        total_cost_per_year = avg_trades_per_year * cost_rate * 2 / 7.5  # 7.5 = 平均持仓数
        ann_after_cost = ((1 + base_ann) ** (1) - total_cost_per_year) if base_ann > -1 else base_ann
        # 更准确的方法: 每笔交易的金额
        estimated_decay = avg_trades_per_year * cost_rate * 2 / 7.5 * 100
        print(f"  {cost_rate*100:.2f}%        {base_ann*100:>+8.1f}%  -{estimated_decay:.1f}% 估计")

    # 实际精确计算
    print(f"\n  精确计算 (假设每次交易成本为成交额的 0.1%):")
    # 重建回测，扣除交易成本
    equity = cfg.initial_capital
    positions = {}
    close = {name: daily_data[name]['close'] for name in daily_data
             if 'close' in daily_data[name].columns}
    signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)
    td = result.equity_curve.index
    cost_rate = 0.001  # 0.1% 单边

    equity_curve = [equity]
    total_cost = 0.0
    prev_date = td[0]

    for date in td[1:]:
        # 出场
        for name, entry_px in list(positions.items()):
            if name not in signals or date not in signals[name].index:
                continue
            curr_px = close[name].loc[date] if date in close[name].index else None
            if curr_px is None or np.isnan(curr_px):
                continue
            if signals[name].loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                pos_value = equity / max(len(positions), 1)
                cost = pos_value * cost_rate  # 卖出成本
                equity -= cost
                total_cost += cost
                del positions[name]

        # 入场
        for name in close:
            if name in positions:
                continue
            if name not in signals or date not in signals[name].index:
                continue
            if signals[name].loc[date] == 1:
                curr_px = close[name].loc[date] if date in close[name].index else None
                if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                    positions[name] = curr_px
                    pos_value = equity / max(len(positions), 1)
                    cost = pos_value * cost_rate  # 买入成本
                    equity -= cost
                    total_cost += cost

        # 日收益
        daily_ret = 0.0
        if positions:
            rets = []
            for name in positions:
                if prev_date in close[name].index and date in close[name].index:
                    p_prev = close[name].loc[prev_date]
                    p_curr = close[name].loc[date]
                    if p_prev > 0 and not np.isnan(p_prev) and not np.isnan(p_curr):
                        rets.append(p_curr / p_prev - 1)
            if rets:
                daily_ret = float(np.mean(rets))
        equity *= (1 + daily_ret)
        equity_curve.append(equity)
        prev_date = date

    eq_cost = pd.Series(equity_curve, index=td)
    total_ret_cost = eq_cost.iloc[-1] / eq_cost.iloc[0] - 1
    ann_ret_cost = (1 + total_ret_cost) ** (1 / years) - 1
    dd_cost = (eq_cost - eq_cost.expanding().max()) / eq_cost.expanding().max()

    print(f"    总交易成本: ¥{total_cost:,.0f}")
    print(f"    原始累计收益: {result.total_return*100:.1f}%")
    print(f"    扣除成本后:   {total_ret_cost*100:.1f}%")
    print(f"    原始年化:     {result.annual_return*100:.1f}%")
    print(f"    扣除成本后:   {ann_ret_cost*100:.1f}%")
    print(f"    原始最大回撤: {result.max_drawdown*100:.1f}%")
    print(f"    扣除成本后:   {dd_cost.min()*100:.1f}%")

    return {"total_cost": total_cost, "ann_ret_cost": ann_ret_cost}


# ============================================================
# 8. 集中度/尾部风险分析
# ============================================================
def analyze_concentration_risk():
    """分析持仓集中度 — 是否过度集中在少数行业。"""
    print("\n" + "=" * 70)
    print("  8. 持仓集中度与尾部风险")
    print("=" * 70)

    daily_data = load_all_daily(SECTOR_POOL)
    cfg = StrategyConfig()
    signals = compute_all_signals(daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days)

    if cfg.benchmark in daily_data:
        td = daily_data[cfg.benchmark].index
    else:
        td = list(daily_data.values())[0].index
    td = td[td >= pd.Timestamp("2015-01-01")]

    close = {name: daily_data[name]['close'] for name in daily_data
             if 'close' in daily_data[name].columns}

    # 记录每天的持仓数
    daily_positions = {}
    positions = {}
    prev_date = None
    for date in td:
        # 出场
        for name, entry_px in list(positions.items()):
            if name not in signals or date not in signals[name].index:
                continue
            curr_px = close[name].loc[date] if date in close[name].index else None
            if curr_px is None or np.isnan(curr_px):
                continue
            if signals[name].loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                del positions[name]

        # 入场
        for name in close:
            if name in positions:
                continue
            if name not in signals or date not in signals[name].index:
                continue
            if signals[name].loc[date] == 1:
                curr_px = close[name].loc[date] if date in close[name].index else None
                if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                    positions[name] = curr_px

        daily_positions[date] = len(positions)
        prev_date = date

    pos_series = pd.Series(daily_positions)

    print(f"  持仓数统计:")
    print(f"    均值: {pos_series.mean():.1f}")
    print(f"    中位: {pos_series.median():.1f}")
    print(f"    最小: {pos_series.min()}")
    print(f"    最大: {pos_series.max()}")
    print(f"    =0 的天数: {(pos_series == 0).sum()} ({(pos_series == 0).mean()*100:.1f}%)")
    print(f"    =1 的天数: {(pos_series == 1).sum()} ({(pos_series == 1).mean()*100:.1f}%)")
    print(f"    >=10 的天数: {(pos_series >= 10).sum()} ({(pos_series >= 10).mean()*100:.1f}%)")

    # 按年统计
    print(f"\n  {'年份':<6} {'平均持仓':>8} {'最小':>6} {'最大':>6}")
    print("  " + "-" * 30)
    for year in range(2016, 2027):
        y_data = pos_series[pos_series.index.year == year]
        if len(y_data) > 0:
            print(f"  {year:<6} {y_data.mean():>7.1f} {y_data.min():>6} {y_data.max():>6}")

    # 最大单日亏损
    result = run_backtest(daily_data, cfg, verbose=False)
    worst_days = result.daily_returns.nsmallest(20)
    print(f"\n  最差20个交易日:")
    for date, ret in worst_days.items():
        print(f"    {str(date)[:10]}  {ret*100:+.2f}%  (持仓: {pos_series.get(date, '?')} 只)")

    return pos_series


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  行业趋势跟踪策略 — 有效性验证分析")
    print("=" * 70)

    # 运行所有分析
    analyze_data_timeline()
    analyze_signal_behavior()
    analyze_sector_contribution()
    analyze_parameter_sensitivity()
    analyze_vs_benchmark()
    rand_results = analyze_randomization(n_trials=200)
    analyze_transaction_costs()
    analyze_concentration_risk()

    print("\n" + "=" * 70)
    print("  分析完成")
    print("=" * 70)

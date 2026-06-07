"""
逐日模拟引擎 — 行业趋势跟踪策略。
每天独立判断每个行业的 MA 趋势信号, 持有所有满足条件的行业(等权)。
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional

from config import StrategyConfig
from signals import compute_all_signals
from engine.metrics import calc_metrics, summary_str


@dataclass
class Trade:
    """单笔交易记录"""
    date: pd.Timestamp
    symbol: str
    action: str          # BUY / SELL / STOP (止损)
    price: float
    ret: float = 0.0     # 持仓期收益
    pnl: float = 0.0     # 盈亏 (兼容 metrics 模块)


@dataclass
class BacktestResult:
    """回测结果"""
    equity_curve: pd.Series
    daily_returns: pd.Series
    trades: List[Trade] = field(default_factory=list)
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    total_trades: int = 0


def run_backtest(
    daily_data: dict,
    cfg: StrategyConfig = None,
    start_date: str = "2015-01-01",
    end_date: str = None,
    verbose: bool = True,
) -> BacktestResult:
    """执行行业趋势跟踪回测。

    Args:
        daily_data: {name: DataFrame with 'close' column}
        cfg: 策略参数
        start_date: 回测起始日期
        end_date: 回测截止日期 (None=数据末尾)
        verbose: 是否打印结果

    Returns:
        BacktestResult
    """
    if cfg is None:
        cfg = StrategyConfig()

    # ---- 1. 预计算所有行业的趋势信号 ----
    signals = compute_all_signals(
        daily_data, cfg.ma_short, cfg.ma_long, cfg.mom_days
    )

    # ---- 2. 确定回测日期范围 ----
    # 使用沪深300的交易日历(或其他任意指数)
    benchmark_name = cfg.benchmark
    if benchmark_name in daily_data:
        td = daily_data[benchmark_name].index
    else:
        # fallback: use first available index
        td = list(daily_data.values())[0].index

    start_ts = pd.Timestamp(start_date)
    if end_date:
        end_ts = pd.Timestamp(end_date)
        td = td[(td >= start_ts) & (td <= end_ts)]
    else:
        td = td[td >= start_ts]

    # ---- 3. 逐日模拟 ----
    # 只交易行业池中的 ETF (signal dict 可能包含基准指数, 需要过滤)
    from config import SECTOR_POOL
    tradable_names = [e.name for e in SECTOR_POOL]
    # 提取 close Series (避免 DataFrame 访问的潜在差异)
    close = {name: daily_data[name]['close'] for name in daily_data
             if name in daily_data and 'close' in daily_data[name].columns}

    positions: Dict[str, float] = {}   # name -> entry_price (当前持仓)
    equity = float(cfg.initial_capital)
    equity_curve = {}
    daily_rets = {}
    trades: List[Trade] = []

    prev_date = None
    for date in td:
        if prev_date is None:
            prev_date = date
            equity_curve[date] = equity
            daily_rets[date] = 0.0
            continue

        # ---- 日收益 (基于上一个交易日结束时的持仓) ----
        # 注意：必须在出场/入场之前计算，因为今天的买卖发生在收盘价，
        # 新买入的品种不应该赚今天的收益，卖出的品种应该赚今天的收益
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

        # ---- 出场检查 (基于今天收盘价) ----
        to_sell = []
        for name, entry_px in list(positions.items()):
            if name not in signals:
                to_sell.append(name)
                continue
            sig = signals[name]
            if date not in sig.index:
                continue
            curr_px = close[name].loc[date] if name in close and date in close[name].index else None
            if curr_px is None or np.isnan(curr_px):
                continue

            # 趋势破了或止损
            if sig.loc[date] == 0 or curr_px < entry_px * (1 - cfg.stop_loss):
                action = "SELL" if sig.loc[date] == 0 else "STOP"
                hold_ret = curr_px / entry_px - 1
                trades.append(Trade(date=date, symbol=name, action=action,
                                     price=curr_px, ret=hold_ret, pnl=hold_ret))
                to_sell.append(name)

        for name in to_sell:
            del positions[name]

        # ---- 入场检查 (基于今天收盘价，明天开始生效) ----
        for name in tradable_names:
            if name in positions:
                continue
            if name not in signals:
                continue
            sig = signals[name]
            if date not in sig.index:
                continue
            if sig.loc[date] == 1:
                curr_px = close[name].loc[date] if name in close and date in close[name].index else None
                if curr_px is not None and not np.isnan(curr_px) and curr_px > 0:
                    positions[name] = curr_px
                    trades.append(Trade(date=date, symbol=name, action="BUY",
                                         price=curr_px))

        equity *= (1 + daily_ret)
        equity_curve[date] = equity
        daily_rets[date] = daily_ret
        prev_date = date

    # ---- 4. 组装结果 ----
    eq_series = pd.Series(equity_curve)
    dr_series = pd.Series(daily_rets)

    result = BacktestResult(
        equity_curve=eq_series,
        daily_returns=dr_series,
        trades=trades,
    )

    # 计算指标
    buy_trades = [t for t in trades if t.action == "BUY"]
    sell_trades = [t for t in trades if t.action in ("SELL", "STOP")]
    m = calc_metrics(eq_series, dr_series, trades)
    result.total_return = m.get("total_return", 0)
    result.annual_return = m.get("annual_return", 0)
    result.sharpe_ratio = m.get("sharpe_ratio", 0)
    result.max_drawdown = m.get("max_drawdown", 0)
    result.calmar_ratio = m.get("calmar_ratio", 0)
    result.total_trades = len(trades)

    if verbose:
        print(summary_str(m))
        print(f"  买入次数: {len(buy_trades)}")
        print(f"  卖出次数: {len(sell_trades)} (止损 {sum(1 for t in sell_trades if t.action=='STOP')})")

    return result

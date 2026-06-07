"""
绩效计算 — 从权益曲线和交易记录提取回测指标。

纯函数, 无I/O, 无状态。
输入: equity_curve + daily_returns + trades
输出: dict with total_return, annual_return, sharpe_ratio, max_drawdown, calmar_ratio, ...

指标说明:
  - total_return:   累计收益率 = (final_equity / initial_capital) - 1
  - annual_return:  年化收益率 = (1 + total_return)^(1/years) - 1
  - annual_volatility: 年化波动率 = daily_returns.std() × sqrt(252)
  - sharpe_ratio:   (年化收益 - 无风险利率) / 年化波动率
  - max_drawdown:   最大回撤 = min(equity / expanding_max - 1)
  - calmar_ratio:   年化收益 / abs(最大回撤) — 风险调整收益的核心指标
  - win_rate:       盈利交易占比 (按卖出交易计算)
  - profit_factor:  总盈利 / 总亏损
"""

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.025   # 无风险利率 2.5%


def calc_metrics(equity_curve: pd.Series, daily_returns: pd.Series,
                 trades: list) -> dict:
    """从权益曲线和交易列表计算所有回测指标。返回 dict。

    收益率类指标基于 equity_curve (包含现金+持仓市值)。
    回撤类指标也基于 equity_curve 的 expanding max。
    交易类指标基于 trades 列表的卖出记录。
    """
    eq = equity_curve
    rets = daily_returns.dropna()
    result = {}

    if len(rets) < 10:
        return result

    # ---- 收益率 ----
    result['total_return'] = float((eq.iloc[-1] / eq.iloc[0]) - 1)

    years = (eq.index[-1] - eq.index[0]).days / 365.25
    if years > 0 and eq.iloc[0] > 0:
        result['annual_return'] = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1)
    else:
        result['annual_return'] = 0.0

    # ---- 风险 ----
    result['annual_volatility'] = float(rets.std() * np.sqrt(252)) if len(rets) > 1 else 0.0

    if result['annual_volatility'] > 0:
        result['sharpe_ratio'] = float(
            (rets.mean() * 252 - RISK_FREE_RATE) / result['annual_volatility'])
    else:
        result['sharpe_ratio'] = 0.0

    # ---- 回撤: equity / expanding_max - 1 ----
    dd = (eq - eq.expanding().max()) / eq.expanding().max()
    result['max_drawdown'] = float(dd.min())

    # 最长回撤持续天数
    cur = max_dur = 0
    for d in dd:
        if d < 0:
            cur += 1
        else:
            max_dur, cur = max(max_dur, cur), 0
    result['max_drawdown_duration'] = int(max(max_dur, cur))

    # Calmar = 年化收益 / 最大回撤绝对值
    if abs(result['max_drawdown']) > 0.001:
        result['calmar_ratio'] = float(
            result['annual_return'] / abs(result['max_drawdown']))
    else:
        result['calmar_ratio'] = 0.0

    # ---- 交易统计 (基于卖出) ----
    sells = [t for t in trades if t.action != "BUY"]
    if sells:
        wins = [t for t in sells if t.pnl > 0]
        result['win_rate'] = float(len(wins) / len(sells))
        tp = sum(t.pnl for t in wins) if wins else 0
        tl = abs(sum(t.pnl for t in sells if t.pnl <= 0))
        result['profit_factor'] = float(tp / tl) if tl > 0 else float("inf")
    else:
        result['win_rate'] = 0.0
        result['profit_factor'] = 0.0

    result['total_trades'] = int(len([t for t in trades if t.action == "BUY"]))
    return result


def summary_str(metrics: dict) -> str:
    """格式化业绩摘要, 用于回测输出"""
    lines = [
        "=" * 60,
        "  回测业绩摘要",
        "=" * 60,
        f"  累计收益率:     {metrics.get('total_return', 0) * 100:8.2f}%",
        f"  年化收益率:     {metrics.get('annual_return', 0) * 100:8.2f}%",
        f"  年化波动率:     {metrics.get('annual_volatility', 0) * 100:8.2f}%",
        f"  Sharpe Ratio:   {metrics.get('sharpe_ratio', 0):8.2f}",
        f"  最大回撤:       {metrics.get('max_drawdown', 0) * 100:8.2f}%",
        f"  Calmar Ratio:   {metrics.get('calmar_ratio', 0):8.2f}",
        f"  胜率:           {metrics.get('win_rate', 0) * 100:8.2f}%",
        f"  盈亏比:         {metrics.get('profit_factor', 0):8.2f}",
        f"  总买入次数:      {metrics.get('total_trades', 0):8d}",
        "=" * 60,
    ]
    return "\n".join(lines)

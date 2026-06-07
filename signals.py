"""
趋势信号计算 — 每个行业独立判断 MA 趋势。
纯函数，不依赖任何状态。
"""

import numpy as np
import pandas as pd


def compute_trend_signal(
    close: pd.Series,
    ma_short: int = 50,
    ma_long: int = 200,
    mom_days: int = 20,
) -> pd.Series:
    """计算每个交易日的趋势信号。

    入场条件 (全部满足):
      1. 价格 > 短MA    (短期趋势向上)
      2. 短MA > 长MA    (中长期趋势确认)
      3. N日动量 > 0     (不在下跌中)

    出场: 上述任一条件不满足

    Args:
        close: 日线收盘价 Series (index=date)
        ma_short: 短期均线周期
        ma_long: 长期均线周期
        mom_days: 动量计算窗口

    Returns:
        pd.Series: 1=持仓, 0=空仓
    """
    vals = close.values
    n = len(vals)
    signal = np.zeros(n, dtype=int)

    for i in range(ma_long, n):
        if np.isnan(vals[i]):
            continue

        # 计算均线 (跳过NaN)
        win_s = vals[i - ma_short + 1:i + 1]
        win_l = vals[i - ma_long + 1:i + 1]
        if np.any(np.isnan(win_s)) or np.any(np.isnan(win_l)):
            continue

        ma_s = np.mean(win_s)
        ma_l = np.mean(win_l)
        if ma_l <= 0:
            continue

        price_above_ma = vals[i] > ma_s
        ma_golden = ma_s > ma_l

        # 动量
        if i >= mom_days and vals[i - mom_days] > 0:
            mom = vals[i] / vals[i - mom_days] - 1
        else:
            mom = -1

        if price_above_ma and ma_golden and mom > 0:
            signal[i] = 1

    return pd.Series(signal, index=close.index, dtype=int)


def compute_all_signals(
    daily_data: dict,
    ma_short: int = 50,
    ma_long: int = 200,
    mom_days: int = 20,
) -> dict:
    """批量计算所有行业的趋势信号。

    Args:
        daily_data: {name: DataFrame with 'close' column}

    Returns:
        {name: pd.Series of 0/1 signals}
    """
    return {
        name: compute_trend_signal(df['close'], ma_short, ma_long, mom_days)
        for name, df in daily_data.items()
        if 'close' in df.columns and len(df) > ma_long
    }

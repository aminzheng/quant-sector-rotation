"""
数据加载器 — 从本项目本地缓存读取日线数据。
不再依赖 quant0 的 data_pipeline，完全独立。
"""

import os
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'output_sector', 'cache', 'daily_data')


def load_daily(name: str, index_code: str) -> pd.DataFrame:
    """读取某个指数的日线缓存。

    Args:
        name: 显示名称 (用于报错)
        index_code: 如 "sh.000016" → 对应文件 "sh000016.parquet"

    Returns:
        DataFrame with 'close' column, or empty DataFrame
    """
    code_clean = index_code.replace('.', '')
    fpath = os.path.join(CACHE_DIR, f'{code_clean}.parquet')
    if not os.path.exists(fpath):
        return pd.DataFrame()
    return pd.read_parquet(fpath)


def load_all_daily(etf_pool: list) -> dict:
    """加载所有 ETF 的日线数据。

    Args:
        etf_pool: ETFConfig 对象列表

    Returns:
        {name: DataFrame with 'close' column}
    """
    result = {}
    for etf in etf_pool:
        ddf = load_daily(etf.name, etf.index_code)
        if not ddf.empty and 'close' in ddf.columns:
            result[etf.name] = ddf
    return result

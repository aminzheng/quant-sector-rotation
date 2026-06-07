"""
行业趋势跟踪策略 — 配置。
每个行业独立判断 MA 趋势，不做截面排名，不做固定调仓。
"""

from dataclasses import dataclass
from typing import List


@dataclass
class ETFConfig:
    """ETF/指数配置"""
    code: str         # ETF代码 (回测不用, 实盘用)
    name: str         # 显示名称
    market: str       # "sh" / "sz"
    index_code: str   # 指数代码 (数据管线用, 如 "sh.000016")


@dataclass
class StrategyConfig:
    """行业趋势策略参数"""
    # 趋势信号: 短MA > 长MA > 且价格在两者之上
    ma_short: int = 50
    ma_long: int = 200

    # 入场额外条件: N日动量 > 0 (避免买入正在下跌的)
    mom_days: int = 20
    mom_min: float = 0.0

    # 出场
    stop_loss: float = 0.10          # 单行业止损 10%

    # 仓位
    max_position_pct: float = 0.20   # 单行业最大仓位 (等权时自动满足)

    # 回测
    warmup_days: int = 200           # 需要最大MA周期作为warmup
    initial_capital: float = 100_000_000

    # 基准
    benchmark: str = "沪深300"


# ---- 行业池 (36只) ----
SECTOR_POOL: List[ETFConfig] = [
    # 金融 (4)
    ETFConfig("159940", "中证金融",      "sh", "sh.000934"),
    ETFConfig("512800", "中证银行",      "sz", "sz.399986"),
    ETFConfig("512070", "800非银",       "sz", "sz.399966"),
    ETFConfig("512880", "证券公司",      "sz", "sz.399975"),
    # 科技 (9)
    ETFConfig("159807", "科技100",       "sz", "sz.399608"),
    ETFConfig("159909", "TMT50",         "sz", "sz.399610"),
    ETFConfig("515880", "国证通信",      "sz", "sz.399389"),
    ETFConfig("588200", "科创芯片",      "sh", "sh.000685"),
    ETFConfig("512980", "中证传媒",      "sz", "sz.399971"),
    ETFConfig("515260", "申万电子",      "sz", "sz.399811"),
    ETFConfig("159998", "计算机指",      "sz", "sz.399363"),
    ETFConfig("159819", "AI50",          "sz", "sz.399284"),
    ETFConfig("159939", "中证信息",      "sh", "sh.000935"),
    # 医疗健康 (3)
    ETFConfig("159859", "国证生物医药",  "sz", "sz.399441"),
    ETFConfig("512170", "中证医疗",      "sz", "sz.399989"),
    ETFConfig("159929", "中证医药",      "sh", "sh.000933"),
    # 基建地产 (4)
    ETFConfig("512200", "地产指数",      "sh", "sh.000006"),
    ETFConfig("159619", "国证基建",      "sz", "sz.399359"),
    ETFConfig("512580", "中证环保",      "sh", "sh.000827"),
    ETFConfig("159611", "国证电力公用",  "sz", "sz.399438"),
    # 周期 (6)
    ETFConfig("515220", "中证煤炭",      "sz", "sz.399998"),
    ETFConfig("516160", "中证新能",      "sz", "sz.399808"),
    ETFConfig("512400", "有色金属",      "sh", "sh.000819"),
    ETFConfig("159652", "黑色金属",      "sz", "sz.399440"),
    ETFConfig("515210", "国证食品",      "sz", "sz.399396"),
    ETFConfig("512690", "中证白酒",      "sz", "sz.399997"),
    # 消费 (4)
    ETFConfig("159928", "中证消费",      "sh", "sh.000932"),
    ETFConfig("512600", "中证主要消费",  "sz", "sz.399932"),
    ETFConfig("159825", "国证农业",      "sz", "sz.399365"),
    # 制造 (4)
    ETFConfig("512660", "中证军工",      "sz", "sz.399967"),
    ETFConfig("516110", "国证汽车",      "sz", "sz.399432"),
    ETFConfig("515700", "中证新能源车",  "sz", "sz.399976"),
    ETFConfig("159804", "中国制造2025",  "sh", "sh.000161"),
    # 跨产业 / ESG / 其他 (3)
    ETFConfig("159940", "300金融地产",   "sz", "sz.399914"),
    ETFConfig("510190", "上证治理",      "sh", "sh.000019"),
    ETFConfig("159950", "上证民企",      "sh", "sh.000049"),
]

SECTOR_NAMES = [e.name for e in SECTOR_POOL]

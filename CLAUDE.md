# CLAUDE.md — Quant Sector Rotation 开发规则

## 项目定位

行业趋势跟踪策略 — 每个行业独立判断 MA 趋势信号，不做截面排名，不做固定调仓。

和 quant0 的宽基温度计策略是完全不同的两个体系：不同数据、不同信号、不同引擎。

## 项目结构

```
quant-sector-rotation/
├── config.py             # 36 行业池 + 策略参数
├── signals.py            # MA 趋势信号计算
├── data_loader.py        # 数据加载 (从 quant0 数据管线)
├── engine/
│   ├── backtest.py       # 逐日模拟引擎
│   └── metrics.py        # 绩效指标
├── data -> ../quant0/data                     # 共享原始数据 (软链接)
├── output_sector/
│   └── cache/            # 本项目独有缓存
├── .claude/
│   ├── memory/           # 本项目记忆
│   └── settings.json     # 本项目设置
└── README.md
```

## 与 quant0 的关系

- 原始数据通过软链接 `data -> ../quant0/data` 共享（分钟线和日线 CSV）
- 缓存独立：`output_sector/cache/` 不从 quant0 共享
- 数据加载通过 `data_loader.py` 隔离，动态 import quant0 的 data_pipeline
- 两项目独立演进，互不影响

## 禁止行为

- **绝不修改 quant0 的代码**（包括 config.py, engine/, live/）
- **绝不 `pip install` 新包到 quant0 环境**（两项目共享同一个 Python 环境）
- **绝不自主部署或重启 quant0 服务**

## 代码风格

- 先规划再写代码 — 非 trivial 改动先设计方案再实现
- 写注释 — 关键逻辑、边界条件、非显而易见的决策都要加注释
- 不使用 emoji（除非用户要求）
- 保持简洁 — 这个项目比 quant0 小得多，不需要过度工程化

## 关键路径

- 原始数据：`data/` (软链接 → ../quant0/data)
- 日线 CSV：`data/daily_from_minute/` (分钟聚合生成)
- 缓存：`output_sector/cache/`
- 回测入口：`engine/backtest.py → run_backtest()`

## 策略参数

默认参数在 `config.py` 的 `StrategyConfig`:
- ma_short = 50, ma_long = 200, mom_days = 20, stop_loss = 0.10
- 修改后直接改 dataclass 默认值或传入新实例

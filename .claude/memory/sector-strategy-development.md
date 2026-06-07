---
name: sector-strategy-development
description: 行业趋势跟踪策略开发历程与核心发现
metadata:
  type: project
---

## 策略起源

从 quant0 的宽基 ETF 池扩展实验演进而来。最初尝试在宽基 V8 框架上加行业 ETF 做候选池，用相同的入场/出场/排名逻辑。经过大量实验后确认：宽基的截面排名+共识出场框架对行业无效。

核心发现：
1. 10日动量在行业截面上 Spearman 相关 ≈ 0，无预测力
2. 行业 ETF 独立波动，不能用"≥2只75°"判断入场
3. 每月底调仓的截面排名方案回撤 -45%+，不可投
4. MA 趋势跟踪（独立判断、不做截面比较）效果最好

## 当前策略

- 每个行业独立判断：价格 > MA50 > MA200 + 动量 > 0
- 仓位由市场决定（0-15只），不预设上限
- 全量回测：+36,428%，Calmar 4.50，回撤 -15.1%
- 需要 OOS 验证和更多稳健性检验

## 架构

- 独立项目 `quant-sector-rotation`，和 quant0 并行
- 共享原始数据（软链接），缓存独立
- data_loader.py 隔离加载 quant0 数据管线

**Why:** 记录行业策略的开发历程，避免下次重复走弯路。
**How to apply:** 所有代码在 quant-sector-rotation 项目中，和 quant0 独立开发。

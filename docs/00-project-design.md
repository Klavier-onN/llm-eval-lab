# 项目设计说明：`llm-eval-lab`

> 一句话定位：不做又一个套壳聊天机器人，而是做一个**面向 AI 评测、AI 应用与 AI 产品数据岗位的统计评测与成本路由决策引擎**。

## 为什么做这个项目

一线 AI 团队在迭代模型、Prompt 与 Agent 工具链时，反复面对三个核心决策问题：

1. **真的变好了吗？** 评测集上准确率涨了 1.5pp，是真实改进还是抽样噪声？在 $N=400$ 条任务上，最小可检测提升（MDE）是多少？
2. **自动裁判（LLM-as-a-Judge）靠谱吗？** 直接用大模型打分往往存在位置偏差（Position Bias）和系统性偏高；如何用少量人工金标审计一致性（Cohen's $\kappa$）并用 Rogan-Gladen 公式校正偏差？
3. **贵模型值这个钱吗？** 前沿大模型往往比小模型贵 10 倍以上；能否用**置信度 / Schema 失败级联路由（Cascade）**让简单任务走小模型、困难/低置信任务自动升级大模型，在保住准确率的同时大幅降本？

## 核心方法链

```text
Task Suite + Traces (Live OpenAI-Compatible API / Recorded Offline Replay)
  → DuckDB SQL 指标层（Accuracy / Schema Pass / P50 & P95 Latency / Cost per 1k）
  → 统计显著性与功效层（Wilson 95% CI / Paired McNemar / Paired Bootstrap / Holm / MDE）
  → LLM-as-a-Judge 审计与校准（Position Bias Flip Rate / Cohen's κ / Rogan-Gladen Calibration）
  → 成本-质量帕累托前沿 & Cascade 级联路由决策
  → 自包含 HTML 报告（纯 SVG）+ Streamlit 阈值模拟器 + GitHub Actions CI 回归门禁
```

## 数据模式说明（严格区分演示回放与真实 API 评测）

- **离线可复现回放模式（`data/demo/`）**：固定随机种子生成结构化任务与带真实统计特征（配对相关性、Judge 位置偏差、长尾延迟、异质难度）的回放 Trace，用于零 API Key 本地/CI 验证整套统计与决策引擎。
- **真实模型 API 评测模式（`scripts/run_eval.py`）**：兼容任意 OpenAI 协议接口（Qwen DashScope / DeepSeek / OpenAI / Gemini），将真实模型响应录制为 `traces.jsonl` 后直接接入同一套统计分析、Judge 校准与路由报告流水线。

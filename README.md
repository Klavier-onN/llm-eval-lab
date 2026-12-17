# LLM / Agent 统计评测与成本路由决策引擎 (`llm-eval-lab`)

> **不靠“拍脑袋看一次跑分”迭代 AI 应用。** 本项目把应用统计学与单位经济决策引入大模型评测：在统一 DuckDB Trace 仓之上，提供 **配对显著性检验（McNemar + Bootstrap + Holm + MDE）→ LLM-as-a-Judge 位置偏差与 Rogan-Gladen 校准 → Schema/置信度级联路由（Cascade）与成本-质量帕累托前沿** 的完整闭环。

---

## 核心解决三个一线 AI 团队痛点

1. **准确率涨了 1.5pp，是真的变好了还是随机波动？**
   - 在同一批评测集上做 **配对 McNemar 检验** 与 **成对 Bootstrap 95% 区间**，配合 **Holm-Bonferroni** 多重比较校正与 **MDE（80% 功效）**，直接给出“样本够不够测出这个提升”的统计判据。
2. **LLM-as-a-Judge 打分靠谱吗？**
   - 在人工金标上审计 **Cohen's κ** 与 A/B 顺序互换的 **位置翻转率（Position Bias）**，并用 **Rogan-Gladen 公式 + Bootstrap 区间** 校正 Judge 的系统性乐观偏差。
3. **贵 10 倍的前沿模型值这个钱吗？**
   - 用 **DuckDB SQL** 核算每千次调用 Token 成本与 P50/P95 延迟，构建 **Schema 校验 + 置信度级联路由**：常规请求走轻量模型，格式失败或低置信度请求自动升级前沿模型，量化“省钱比例 vs 准确率保留率”。

---

## 离线基准预览（400 题配对回放，零 API Key 一键复现）

![配对准确率提升与 95% 区间](docs/figures/paired_diff.svg)

![LLM-as-a-Judge 偏差审计与 Rogan-Gladen 校准](docs/figures/judge_calibration.svg)

![成本-质量帕累托前沿与级联路由](docs/figures/pareto_cascade.svg)

---

## 快速开始（离线可复现模式，无需 API Key）

```bash
uv sync --extra dev
python scripts/generate_demo_traces.py   # 生成固定种子的离线评测集与回放 Trace
python -m pytest                         # 运行统计、Judge 校准、路由与端到端测试
python -m src.main --out reports/report.html  # 生成一页自包含 HTML 报告与 SVG 图表
streamlit run app/streamlit_app.py       # 打开交互式级联路由与成本模拟面板
```

### 接入真实大模型 API（兼容 Qwen / DeepSeek / OpenAI / Gemini）

`scripts/run_eval.py` 采用标准 OpenAI 协议，可将真实 API 响应录制为相同结构的 `traces.jsonl`，无缝接入同一套统计与路由报告流水线：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
python scripts/run_eval.py \
  --model qwen-plus --system-id qwen-plus-v1 \
  --tasks data/demo/eval_tasks.jsonl \
  --out data/live/traces.jsonl --limit 50
```

---

## 项目结构

```text
├── sql/
│   ├── 01_stg_traces.sql        Trace 标准化视图
│   └── 02_model_summary.sql     Accuracy / Schema Pass / P50 & P95 延迟 / Cost per 1k
├── src/
│   ├── schema.py                JSON / Tool-call 强校验与 Trace 加载
│   ├── warehouse.py             DuckDB SQL 执行层
│   ├── stats.py                 Wilson CI / 配对 McNemar / Paired Bootstrap / Holm / MDE
│   ├── judge.py                 Cohen's κ / Position Bias / Rogan-Gladen 偏差校准
│   ├── router.py                帕累托前沿与 Schema/置信度 Cascade 级联路由
│   ├── charts.py                零依赖纯 SVG 矢量图（白底兼容深色模式）
│   ├── report.py                一页自包含 HTML 评测报告
│   └── main.py                  端到端 CLI 入口与 results.json 导出
├── scripts/
│   ├── generate_demo_traces.py  固定种子离线回放 Trace 生成器
│   └── run_eval.py              兼容 OpenAI 协议的真实模型 API 评测录制器
├── app/streamlit_app.py         交互式级联阈值 τ 与成本模拟面板
├── tests/                       统计恒等式、Judge 校准、路由边界与端到端测试
├── docs/
│   ├── 00-project-design.md     选题与架构设计说明
│   └── adr/                     三篇方法学决策卡（001–003）
└── .github/workflows/ci.yml     Lint + 离线评测 + pytest + 报告 Artifact 门禁
```

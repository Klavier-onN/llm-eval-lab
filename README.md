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

### GSM8K 公开题集与免费模型实验

仓库中的图表和报告使用合成数据。下列实验单独写入 Git 忽略的 `data/live/`。从 [OpenAI GSM8K](https://github.com/openai/grade-school-math) test 的 1,319 题中按种子 2026 无放回抽取 200 题，下载后核对 SHA-256。以标准解中计算标记的次数作为难度代理，≤2 步 60 题，3–4 步 101 题，≥5 步 39 题。仅发送题干，按 JSON 的 `answer` 数值精确判分。

在本机设置 `GLM_API_KEY`，确认 [GLM-4.7-Flash](https://docs.bigmodel.cn/cn/guide/models/free/glm-4.7-flash) 仍免费。脚本固定模型，按零单价记录，不切换模型。三组提示词分别要求直接作答、列出计算、列式复核。属于同模型的提示词对照实验。

```bash
python -m pip install -e ".[live]"
python -m scripts.prepare_gsm8k
bash scripts/run_flash.sh --limit 1
bash scripts/run_flash.sh
python -m src.main --traces data/live/traces.jsonl --baseline direct --cheap direct --strong steps \
  --out data/live/report.html --save-figures data/live/figures
```

按系统和题号续跑，修改题目或提示词后请另建输出文件或使用新系统 ID。报告按系统、类别、难度统计样本量和准确率，展示每类错误的首例。优先判断 JSON 解析、对象类型、缺字段，再检查工具、参数及答案。工具任务需要提供 `expected_tool` 和 `expected_arguments`，对照响应的 `tool` 和 `arguments`。答案错误需结合原文进一步核查原因。历史合成 Trace 只能按已有标志粗分。

### 60 对盲审与留出校准

```bash
python -m scripts.run_judge prepare --candidate steps --baseline direct --n 60
python -m scripts.run_judge judge
# 人工独立填写 review.jsonl 后执行
python -m scripts.run_judge audit
```

只把 `data/live/review/review.jsonl` 交给标注员。逐题将 `human_winner` 填为 `"A"`、`"B"` 或 `"tie"`，依次看数值正确性、JSON 合规、计算过程可靠性，不按篇幅打分。不要改其他字段。映射单独保存。裁判交换 A/B 调用两次，换回原身份后统计三分类翻转率，翻转也可能来自采样波动。裁判与被评系统同源，可能有自偏好。

κ 和校准使用首次裁判的候选胜出标签，平局计为未胜。随机样本前半估计灵敏度和特异度，后半比较原始、校准、人工胜率。校准集缺少任一类或两率之和 ≤1.05 时不报校准值。将 `--audit-summary data/live/review/summary.json` 加到上述报告命令即可展示留出结果。演示报告的同样本校准仅展示公式，不能证明泛化改善。

### 离线回归门禁

```bash
python -m scripts.check_gate --traces data/demo/traces.jsonl \
  --baseline small-zero-shot --candidate small-schema-v2 --max-p95-ms 1000 --max-cost-1k 0.18
```

CI 使用固定种子的离线样本，不调用 API。示例阈值为候选 P95 ≤ 1000 ms、千次成本 ≤ 0.18 美元。任一超限、准确率下降且双侧精确 McNemar p < 0.05、题号重复或配对不完整都会返回非零退出码。未显著退化不能证明等效。线上版本比较需换成相同题集上的真实基线和候选 Trace，并按业务预算指定阈值。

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

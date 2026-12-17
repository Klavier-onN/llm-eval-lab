# LLM Eval Lab · 提示词评测、裁判审计与成本路由

在 200 道 GSM8K 数学题上，GLM-4.7-Flash 使用分步计算提示词答对 **160 题**，直接作答答对 **51 题**。另抽取 60 对回答盲审，同一模型担任裁判时，**15 对在交换位置后改变了判定**。本项目把数值判分、人工偏好和裁判偏差分开评估。

[评测汇总 JSON](docs/results/gsm8k.json) · [裁判审计 JSON](docs/results/judge.json) · [复跑实测](#复跑实测) · [离线回归门禁](#离线回归门禁)

## 真实评测 · 三种提示词如何影响数学题准确率

2026-12-17，从 [GSM8K 测试集](https://github.com/openai/grade-school-math) 的 1,319 题中按种子 2026 无放回抽取 200 题。固定 `glm-4.7-flash`，温度 0，关闭思考模式。三组提示词使用相同题目，模型只收到题干，按 JSON 的 `answer` 与标准答案数值相等判分。

受免费接口限流影响，前 30 题逐题请求，后 170 题固定分成 34 批，每批 5 题。共 192 次成功请求、600 条题级回答。两种模式的题目不同，合计只做描述，提示词比较在各模式内配对进行。

| 提示词 | 单题请求（30 题） | 五题请求（170 题） | 合计（200 题） |
|---|---:|---:|---:|
| `direct` 直接作答 | 9/30（30.0%） | 42/170（24.7%） | 51/200（25.5%） |
| `steps` 先写计算过程 | **27/30（90.0%）** | **133/170（78.2%）** | **160/200（80.0%）** |
| `verify` 列式并复核 | 10/30（33.3%） | 43/170（25.3%） | 53/200（26.5%） |

**分步计算的优势在两种模式下都能观察到。** 相对直接作答，单题模式准确率提升 60.0 个百分点（95% 区间 43.3 至 76.7）。五题模式中，96 题由错变对，5 题由对变错，净提升 53.5 个百分点（95% 区间 44.1 至 62.4）。区间来自 10,000 次配对 Bootstrap，单题模式重抽题目，五题模式重抽整批，保留同一请求内的相关性。

**复核提示的收益不明确。** 五题模式下，`verify` 仅提升 0.6 个百分点（95% 区间 −4.1 至 5.3）。尽管要求先复核再回答，170 条输出都把 `check` 写在 `answer` 之后。字段顺序能反映格式遵循情况，无法证明模型内部的推理顺序。

> **失败样本 · GSM8K test 第 244 题**　套餐共有 1,000 分钟，每天通话 15 分钟，持续 30 天，另用 300 分钟。`verify` 正确列出 `1000 - 450 - 300`，却给出 550，且自报置信度为 1。`steps` 先算出已用 750 分钟，再得出正确答案 250。三组共 600 条回答都有有效的答案字段，仍需单独核对数值。

## 真实审计 · 裁判与人工判断有多一致

从上述回答中随机抽 60 题，比较 `steps` 和 `direct`。人工看不到配置名和裁判分数，两种配置各有 30 次放在 A 位。按数值正确性、JSON 合规性和计算过程判定 A 胜、B 胜或平局。原文风格可能透露配置。

GLM-4.7-Flash 担任同源裁判。10 对逐对评判，50 对按每批 5 对评判，正反序分开发送。共 **40 次成功请求、120 个方向判定**。反序结果先还原到原回答身份，再统计一致率与换序变化。表中 κ 是正序与人工的三分类 Cohen’s κ。

| 每次裁判的样本数 | 正序与人工一致 | 反序与人工一致 | 三分类 κ | 换序改变判定 |
|---|---:|---:|---:|---:|
| 1 对 | 4/10（40%） | 5/10（50%） | −0.176 | 1/10（10%） |
| 5 对 | 36/50（72%） | 33/50（66%） | 0.471 | 14/50（28%） |
| 合计 | 40/60（66.7%） | 38/60（63.3%） | **0.364** | **15/60（25%）** |

15 对变化中，10 对胜负互换，5 对涉及平局。换序变化也可能受生成波动影响。两组题目不同，单对样本仅 10 对，无法据此断言批量评判更可靠。

**裁判更常选分步回答。** 人工判定分步胜、直接胜、平局分别为 34、18、8 对，正序裁判分别为 44、9、7 对。裁判估计的分步胜率比人工高 16.7 个百分点。这里衡量回答偏好，与上面的数学题正确率口径不同。

### 留出验证中，校准扩大了误差

将分步胜出记为 1，直接胜或平局记为 0。每种请求模式按抽样顺序各取前半拟合、后半验证，同批样本不拆分。两部分各含 5 个单对和 5 个五对批次。拟合集灵敏度为 17/17，特异度为 6/13。

| 留出集（30 对） | 分步胜率 | 与人工胜率的绝对误差 |
|---|---:|---:|
| 人工标注 | 17/30（56.7%） | — |
| 正序裁判 | 20/30（66.7%） | 10.0 个百分点 |
| Rogan–Gladen 校准 | 27.8% | **28.9 个百分点** |

拟合集有 7/13 个负例被误判为分步胜，留出集只有 4/13。沿用拟合集的误判率会过度下调胜率。每部分仅 13 个负例，估计容易波动。**本轮保留人工胜率作为参照，暂不采用校准值做上线决策。**

## 离线演示 · 400 道合成任务

以下三张图、`reports/` 中的示例报告和 CI 回放均使用固定种子的合成数据，展示配对检验、裁判校准和级联路由。真实评测只使用一个免费模型，不据此估算跨模型成本节省。

![配对准确率提升与 95% 区间](docs/figures/paired_diff.svg)

![LLM-as-a-Judge 偏差审计与 Rogan-Gladen 校准](docs/figures/judge_calibration.svg)

![成本-质量帕累托前沿与级联路由](docs/figures/pareto_cascade.svg)

---

## 快速开始（离线可复现模式，无需 API Key）

```bash
python -m pip install -e ".[dev]"
python scripts/generate_demo_traces.py   # 生成固定种子的离线评测集与回放 Trace
python -m pytest                         # 运行统计、Judge 校准、路由与端到端测试
python -m src.main --out reports/report.html  # 生成一页自包含 HTML 报告与 SVG 图表
streamlit run app/streamlit_app.py       # 打开交互式级联路由与成本模拟面板
```

## 复跑实测

在全新工作目录中安装依赖，设置环境变量 `GLM_API_KEY`，并先核对 [GLM-4.7-Flash](https://docs.bigmodel.cn/cn/guide/models/free/glm-4.7-flash) 当前价格。脚本按零单价记录，不切换模型。限流时会退避重试，重新执行可跳过已保存的请求。模型服务可能更新，复跑数值会有差异。

```bash
python -m pip install -e ".[live]"
python -m scripts.prepare_gsm8k
python -m scripts.run_flash --limit 30
python -m scripts.batch_flash
python -m scripts.report_batches
```

题集下载后核对 SHA-256。题级记录写入 `data/live/all_traces.jsonl`，分模式报告写入 `data/live/report.html`。五题请求的延迟和 Token 用量按整个请求记录。原始回答、人工标注和本地报告由 Git 忽略，仓库仅保留[实测汇总](docs/results/)。

### 双向裁判与人工盲审

```bash
python -m scripts.run_judge prepare --traces data/live/all_traces.jsonl --candidate steps --baseline direct --n 60
python -m scripts.review_page
python -m scripts.run_judge judge --limit 10
python -m scripts.batch_judge
```

只向标注员提供 `data/live/review/index.html`。独立完成 60 对后，将导出的 `human_labels.jsonl` 放入 `data/live/review/`，运行 `python -m scripts.report_judge`。脚本核对原文、题号和正反序映射，生成 `data/live/review/report.html` 与 `summary.json`。其中 `kappa` 对应二分类，`all.kappa3` 对应上表的三分类。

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
│   ├── batch_flash.py           GSM8K 五题分批评测
│   ├── batch_judge.py           双向裁判与断点续跑
│   ├── report_judge.py          人工盲审与留出校准
│   └── run_eval.py              兼容 OpenAI 协议的真实模型 API 评测录制器
├── app/streamlit_app.py         交互式级联阈值 τ 与成本模拟面板
├── tests/                       统计恒等式、Judge 校准、路由边界与端到端测试
├── docs/
│   ├── 00-project-design.md     选题与架构设计说明
│   └── adr/                     三篇方法学决策卡（001–003）
└── .github/workflows/ci.yml     Lint + 离线评测 + pytest + 报告 Artifact 门禁
```

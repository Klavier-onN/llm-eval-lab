# ADR 002: LLM-as-a-Judge 必须经过人工金标审计与偏差校正

## 背景
在开放式或半结构化任务上，团队常用大模型充当自动裁判（LLM-as-a-Judge）。但自动裁判存在两类系统性误差：
1. **位置偏差（Position Bias）**：成对比较 A vs B 时，把两者顺序互换后裁判结论发生翻转；
2. **灵敏度/特异度不完美**：当 Judge 存在假阳性（$q_0 < 1$）或漏判（$q_1 < 1$）时，原始 Judge 通过率 $\hat{p}_{\text{raw}}$ 是有偏估计。

## 决策
- 在人工金标子集上同时估计 Judge 的灵敏度 $q_1$、特异度 $q_0$ 与 **Cohen's $\kappa$**；
- 成对评测必须做 A/B 顺序互换，显式报告 **位置翻转率（Position Flip Rate）**；
- 使用 **Rogan-Gladen 校准估计量** $\hat{\theta} = \frac{\hat{p}_{\text{raw}} + q_0 - 1}{q_1 + q_0 - 1}$ 还原真实通过率，并通过 Bootstrap 传播金标抽样不确定性。

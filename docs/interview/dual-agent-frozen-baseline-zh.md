# 双 Agent 冻结基线与面试口径

> 本文记录的是第一版“主 Agent + 风险 Verifier”历史负基线，不是当前 Evidence Builder / Blind
> Claim Auditor 协议。当前架构与后续结果见
> [双 Agent Case Board 实验](../evaluation/agent-collaboration-experiment-zh.md)。

## 项目到底是什么

FinDoc Agent 是一个面向中文上市公司年报的证据优先双 Agent 系统，不是以“接入了 RAG”作为
卖点的问答 Demo。

- 主 Agent：识别任务、拆解事实要求、选择检索/页面检查/表格读取/Decimal 计算工具，并对最终
  claim-citation 结果负责。
- 验证 Agent：使用隔离上下文复核高风险抽取，决定接受、拒答、修复或转人工；它不共享主
  Agent 的对话历史。
- 本地控制层：限制工具参数、轮数、证据范围、停止条件和引用完整性。检索、OCR、Document IR
  和表格 sidecar 是 Agent 的 grounding 与工具基础设施，不是产品叙事的中心。

## 首次 frozen 配对结果

数据集为 `agent-hard-v3 frozen_test`：48 题、8 家公司、2023–2024 年官方年报，绑定 sealed
index `ef0210d6e04c3a281cdf`。两组结果共用完全相同的主 Agent 轨迹；双 Agent 组在其上执行
风险路由和验证，因此可以逐题配对，而不是比较两次随机运行。

| 指标 | 单 Agent | 双 Agent | 变化 |
|---|---:|---:|---:|
| 整例通过率 | 66.7% | 64.6% | -2.1pp |
| 原子事实准确率 | 68.9% | 65.3% | -3.6pp |
| 行为准确率 | 89.6% | 81.3% | -8.3pp |
| claim 引用完整率 | 100.0% | 80.0% | -20.0pp |
| 平均延迟 | 8.86s | 9.94s | +1.09s |
| 估算模型成本（48 题） | ¥0.483 | ¥0.575 | +¥0.091 |

双 Agent 工作流覆盖 28 题，其中 19 题命中路由，17 题真正调用验证模型，2 题在模型调用前被
本地风险门禁终止。结果是 0 个整例被修复、1 个整例发生回退，净变化 -1。

这次实验不支持“双 Agent 比单 Agent 更准”的结论。它支持的结论是：第二个模型不是天然的
质量增益；当前策略提高了成本和延迟，同时过度拒答、转人工或破坏了已完整的引用契约。

## 失败后如何重构

没有在旧 Verifier 上增加更多辩论轮数，而是把协作协议改为：

- Agent 1 输出 proof-carrying 事实账本；
- Agent 2 不看 Builder claim，围绕 requirement 独立重新取证；
- Agent 2 发现错误时必须提交修正版 claim 和 citation；
- Builder 只回应一次，最终由确定性 Resolver 逐事实裁决；
- 两者通过 Case Board 事件 ID 和固定 Evidence Index 协作，不共享对话历史。

新协议在正常 calibration/dev 上保持 0 fixed / 0 regressed，在 10 个受控数值 fault 上实现 10/10
修复；100 case、16 worker 的并发实验中 225/225 个任务完成且 0 个状态不变量错误。自然集仍没有
真实修复，所以这证明“具备可修能力和并发正确性”，仍不证明“双 Agent 更准”。

## 发布门禁为什么仍然失败

frozen 48/48 已完成项目维护者逐题人工核验，结构化账本也已落盘。审计报告仍失败，是因为
frozen 运行后加入了“不可信文档内容不得作为指令”的新提示词契约：历史轨迹的主 Agent 和
Verifier prompt revision 均已过期。因此它可以作为人工核验过的历史配对基线，但不能证明当前
prompt 下的代码可发布。

若要形成下一次真正的外部成绩，应先在 calibration/dev 上固定新的风险路由，再预注册并封存
新的 holdout；不能看过这 48 题的失败样例后继续调参，再把同一集合称作盲测。

## 三个失败样例怎么讲

- `v3_000063_y24_core`：单 Agent 原本整例通过，双 Agent 的本地 claim-risk gate 在调用模型前
  拒绝，导致整例回退。说明规则门禁也需要测假阳性率。
- `v3_002352_y24_network`：Verifier 选择拒答，使原本正确的任务行为变错。说明验证 Agent 的
  目标不能只优化“少犯错”，还要惩罚不必要拒答。
- `v3_600309_y23_rd`：Verifier 转人工，使自动完成能力下降。说明人工升级率必须和准确率、成本、
  延迟一起报告。

## 面试时的 90 秒版本

> 我做的是一个证据优先的双 Agent 文档系统。主 Agent 会把年报问题拆成事实要求，调用检索、
> 页面检查、结构化表格和 Decimal 计算工具；第二个 Agent 不参与普通问答，只在高风险证据链上
> 用隔离上下文做复核。两者外面还有确定性的引用和风险门禁，所以模型不能自行伪造工具结果。
>
> 我专门做了 48 题 frozen 的单 Agent/双 Agent 配对实验。结果并不好看：单 Agent 整例通过率
> 66.7%，双 Agent 64.6%，验证层额外产生 23 次请求，平均延迟从 8.86 秒升到 9.94 秒，成本也
> 上升约 19%。它没有修复整例，反而回退 1 例。这个结果让我确认“双 Agent”不是架构图上多画
> 一个框就更可靠，关键是路由假阳性、拒答代价和验证目标是否正确。我把失败逐例固化进审计，
> 并禁止在看过 frozen 后继续调参冒充盲测。人工核验账本、sealed index 和 prompt revision 都由
> 机器检查；当前人工核验已完成，剩余阻塞项是历史轨迹不匹配当前 prompt。

## 可复现证据

- 单 Agent 原始报告：`reports/agent/agent-hard-v3-frozen-single-agent.json`
- 双 Agent 原始报告：`reports/agent/agent-hard-v3-frozen-dual-agent.json`
- 发布审计：`reports/validation/agent-hard-v3-frozen-release.json`
- 人工审核账本：`data/evaluation/agent-hard-v3-frozen-review.json`
- 审计命令：`uv run python scripts/audit_agent_frozen_release.py --require-ready`

# 双 Agent Case Board 实验

更新日期：2026-08-24。

## 假设

双 Agent 不通过共享对话历史协作，而通过两类外部状态：

1. 不可变 Evidence Index：保存文档、chunk、页面、表格和视觉证据；每个 Case 固定 `index_id`。
2. 事务化 Case Board：保存 Builder Proposal、Blind Audit、Challenge、Builder Response 和
   Resolution；每次写入携带期望版本和幂等键。

Controller、Resolver 和 Renderer 是确定性程序，不算第三个 Agent。Auditor 的身份不构成最终
权威；修正必须携带独立 claim 和 evidence，Builder 有且只有一次结构化响应机会。

## 第一阶段：协作状态与并发

实现：`src/findoc_rag/agent_collaboration.py`。

- SQLite WAL 单节点 Case Board；
- append-only Case Event；
- 乐观 `case_version`；
- tenant + idempotency key 唯一约束；
- 每个 requirement 最多一个最终 Resolution；
- Proposal、Audit、Response、Resolution 均使用严格 Pydantic 协议；
- Case 和所有 Evidence Reference 必须绑定同一 `index_id`；
- Agent 格式错误或超时时使用 `verification_degraded`，保留 Builder claim；
- 多事实 Case 逐 claim 裁决，最后显式提交 `case_completed`。

执行命令：

```bash
uv run python scripts/run_agent_collaboration_concurrency.py --cases 100 --workers 16
```

结果：100 个 Case、16 个并发 Worker，每例注入重复 Builder 投递、过期版本、错误 index、重复
Resolution、竞争 Resolution 和存储重启。共尝试 1000 次操作，0 个不变量错误；本次机器上耗时
约 6 秒。详细报告见
`reports/validation/agent-collaboration-concurrency.json`。

该结果只证明单节点协议的正确性，不代表分布式吞吐，也不代表回答质量。SQLite 会串行化写入；
未来多进程/多节点应在保持接口和约束不变的情况下替换为 PostgreSQL 与外部队列。

## 第二阶段：calibration/dev Shadow 投影

现有 P4-E calibration/dev 主 Agent 与 Verifier 轨迹被离线映射到新协议，没有产生模型调用，也
没有使用 frozen 调参。

| 数据 | Case | Builder claims | 绑定 evidence | Verifier 模型调用 | 自动修复 | fixed / regressed |
|---|---:|---:|---:|---:|---:|---:|
| calibration extract | 14 | 58 | 58（100%） | 10 | 0 | 0 / 0 |
| dev extract | 14 | 51 | 51（100%） | 8 | 0 | 0 / 0 |

结论：

- 可以启用 non-destructive shadow，因为 shadow 不覆盖 Builder，投影回退为 0；
- 不能授予 Auditor 自动修正或否决权，因为现有轨迹仍是“读取候选证据后审核”，不是 blind
  independent retrieval，并且 18 次模型调用产生 0 次自动修复；
- 下一实验必须实现 proof-carrying `correct`、Auditor 独立检索/页面/表格/视觉/计算工具，然后
  只在 calibration/dev 运行新的配对轨迹。

详细报告见 `reports/validation/agent-collaboration-shadow-baseline.json`。

## 第三阶段：Claim Auditor 独立取证就绪度

实现：`src/findoc_rag/independent_auditor.py`。

Auditor 现在接收单独的 `IndependentAuditRequest`，该协议不含 Builder claim、Builder 引用或
`candidate_evidence_chunk_ids`。现有 requirement 描述中可能带有 Builder 生成的答案数值，因此
进入 Auditor 前会移除非时间数值与单位。Auditor 使用相同的固定 `index_id`，但为每个 requirement
重新执行检索；模型上下文只包含去值后的 requirement 和独立证据目录。模型/协议失败时输出
`degraded`，后续裁决器保留 Builder claim。

在没有模型调用的前提下，先验证独立证据路径。使用 lexical Top-8、candidate-24，在
calibration/dev extract 各 14 例中，实际路由 10 个已有答案和原子清单的 case；拒答与澄清例不路由。

| 数据 | eligible Case | Requirement | Case 金证据全覆盖 | Requirement 命中任一金页 | 空检索 | 与 Builder 证据重合 |
|---|---:|---:|---:|---:|---:|---:|
| calibration extract | 10 | 58 | 100% | 98.3% | 0 | 87.9% |
| dev extract | 10 | 51 | 100% | 96.1% | 0 | 100% |

执行命令：

```bash
uv run python scripts/evaluate_independent_auditor_retrieval.py
```

详细报告见 `reports/validation/independent-auditor-retrieval.json`。

独立检索达到预注册的就绪门槛后，使用 Agent 1 的同一 provider credential、endpoint 和模型配置
执行了真实 blind claim shadow。20 个 eligible case 各产生一次 Agent 2 模型调用；初次运行发现逐
requirement packet 禁止复用证据与共享 Evidence Index 语义冲突，改为允许同一 case 的独立证据批次
内部复用后，只重跑降级 case，最终 20 个 case 全部协议有效。

| 数据 | 调用 | input / output tokens | 平均模型延迟 | corroborate | challenge | insufficient |
|---|---:|---:|---:|---:|---:|---:|
| calibration extract | 10 | 127,789 / 6,470 | 3.74s | 24 | 32 | 2 |
| dev extract | 10 | 108,850 / 6,055 | 3.44s | 28 | 19 | 4 |

将 Auditor 独立候选整体投影为答案（仅用于本地打分，不修改 Builder）后：

| 数据 | Builder case pass | Auditor candidate case pass | fixed | regressed |
|---|---:|---:|---:|---:|
| calibration extract eligible | 80% | 70% | 0 | 1 |
| dev extract eligible | 90% | 80% | 0 | 1 |

详细模型报告见 `reports/agent/agent-hard-v3-independent-auditor-shadow-v3.json`。

结论：现在确实运行了两个 Agent，但 Auditor 独立候选仍是负优化，不能直接替换 Builder，也不能
获得自动修正权限。下一步不是增加 Auditor 调用次数，而是降低 challenge 泛滥，并通过 Builder
一次响应和确定性 Resolver 只提交双方证据收敛的修正。Requirement 级金页命中不是事实正确率：
同一事实可能在未标注页重复披露，反过来命中金页也不保证选择了正确行、口径和单位。

## 第四阶段：Builder 一次回应与确定性 Resolver

实现：`src/findoc_rag/builder_response.py`。对 `challenge / insufficient` requirement 批量触发每个
case 最多一次 Builder 回应；Builder 可选择 `accept_correction / defend_original / revise /
cannot_resolve`。Resolver 只自动应用 `accept_correction` 和携带新证据的 `revise`；回应失败、双方
不收敛或 Builder 坚持原答案时标记 unresolved，并由非破坏投影保留原 claim。

| 数据 | Builder 回应调用 | input / output tokens | 平均模型延迟 | defend | 应用修正 | fixed / regressed |
|---|---:|---:|---:|---:|---:|---:|
| calibration extract | 9 | 38,415 / 5,887 | 3.73s | 34 | 0 | 0 / 0 |
| dev extract | 7 | 27,816 / 3,910 | 3.59s | 23 | 0 | 0 / 0 |

真实闭环共增加 16 次 Builder 模型调用；57 个争议全部返回 `defend_original`，没有
`accept_correction` 或 `revise`，因此 Resolver 应用修正为 0。最终 case pass 与 Builder 基线相同：
calibration 80%，dev 90%。详细报告见
`reports/agent/agent-hard-v3-builder-response-resolution.json`。

结论：闭环已经落地并避免误杀，但当前策略仍没有质量收益。失败原因从“Verifier 只能拒绝”变成了
“Auditor challenge 过多，Builder 对所有反证都自我坚持”。继续增加辩论轮数只会增加成本；下一步
应在进入 Builder 回应前使用单位等价、数值子集、主体/年份/口径等确定性规则过滤伪冲突，并专门
构造能被 Auditor 修复的 calibration fault cases。

## 第五阶段：冲突降噪与修复性 Fault 实验

确定性比较器新增以下兼容规则：年份与答案数值分离；亿元、百万元等金额统一换算为人民币基础单位；
基点统一换算为百分比；同一数值类型存在交集时允许一方携带额外同比或补充数字。对已保存的 blind
claim 离线重分类，不新增模型调用：

- challenge：51 → 5，减少 46（90.2%）；
- corroborate：52 → 98；
- insufficient：保持 6。

使用过滤后的结果重跑正常集，Builder 回应调用从 16 降至 4，input tokens 从 66,231 降至
14,805，output tokens 从 9,797 降至 1,964；case pass 不变，仍为 0 fixed / 0 regressed / 0
应用修正。报告见
`reports/agent/agent-hard-v3-builder-response-resolution-filtered-v2.json`。

随后只选择原本整例正确、Auditor 全部 corroborate 的 case，在 blind Auditor 已完成后修改一个
Builder claim 的财务数值；证据、Auditor claim 和金标均不修改，且金标不进入任一模型上下文。
每个 split 选择 5 例：

| 数据 | Fault | Auditor 检出 | Builder 接受修正 | Resolver 应用 | 恢复整例通过 |
|---|---:|---:|---:|---:|---:|
| calibration | 5 | 5 | 5 | 5 | 5 |
| dev | 5 | 5 | 5 | 5 | 5 |

10 个 claim-only 数值错误实现 100% 检出和 100% 整例修复。报告见
`reports/agent/agent-hard-v3-dual-agent-repair-faults-v2.json`。

结论：双 Agent 闭环现在同时满足“正常样本不误修”和“受控数值错误可修复”，证明 Agent 2 不再
只是拒绝器。不过 fault 类型仍单一，且自然 calibration/dev 仍未产生真实 fixed，因此自动纠错
保持关闭。下一门槛是加入单位、正负号、年份、主体和口径错配 fault，并在新预注册 holdout 上验证。

## 晋级门槛

Auditor 从 shadow 晋级为可写结果之前必须同时满足：

- calibration 与 dev 均 `fixed > regressed`；
- 正确整例误杀为 0；
- 至少出现由独立反证驱动的有效 `correct`；
- schema、超时和工具故障不清空 Builder claim；
- 无混合 index、重复 Resolution 或跨 tenant 读取；
- 成本增幅不超过 25%，P95 延迟增幅不超过 15%。

旧 frozen 只保留为历史失败基线。新协议固定后需要预注册新 holdout，再做独立双审和一次盲测。

## 第六阶段：高并发事件通信闭环

高并发模式不是两个 Agent 互相传对话，也不是共享内存。两者只通过 Case Board 交换事件 ID；事实
正文、页码、表格和计算结果继续由固定 `index_id` 的 Evidence Index 共享。通信链为：

`Builder Proposal → audit_claim → Audit → respond_to_dispute（仅争议）→ Response →
resolve_claim → Resolution`。

Case Board 新增持久任务队列：任务按 tenant 和角色隔离；领取使用有期限的 lease；慢模型调用可续租；
worker 崩溃后任务自动重领；失败按次数重试后进入 dead letter；事件和任务均有幂等键。任务载荷只含
`proposal_event_id / audit_event_id / response_event_id`，不复制 claim、证据正文或 Agent 对话历史。
事件已提交但下游任务尚未创建时，reconciler 通过事件重放补建同一幂等任务，覆盖两步之间的崩溃窗口。

执行命令：

```bash
uv run python scripts/run_dual_agent_queue_concurrency.py --cases 100 --workers 16
```

100 个 case 使用 16 个并发 worker，200 次重复 Proposal 提交最终只产生 100 个 Proposal 事件；按
固定规则注入首轮 worker 崩溃，并使用极短 0.2 秒 lease 制造额外租约换手。最终 225/225 个任务完成，
共提交 425 个事件，0 个重复 Resolution、跨 index、断序或载荷泄漏错误。报告见
`reports/agent/dual-agent-queue-concurrency.json`。

这个结果证明单机 SQLite 原型在 at-least-once 投递下能保持协议正确性，不证明生产吞吐。真实高并发
部署应保持事件、幂等、lease 和 pinned index 语义不变，把 Case Board 换为 PostgreSQL，把任务通知
换为 Redis Streams、RabbitMQ、Kafka 或云队列；Evidence Index 仍是共享数据面，不应塞进消息队列。

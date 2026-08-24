# 双 Agent 协作与高并发架构

## 1. 目标与边界

FinDoc Agent 的两个模型角色不是“回答者 + 裁判”，也不通过共享聊天记录辩论：

- **Evidence Builder** 负责拆解 requirement、调用检索/PDF/表格/计算工具，并提交携带证据的事实
  proposal；
- **Claim Auditor** 在看不到 Builder claim 和推理过程的条件下独立取证，再提交 corroborate、
  challenge、insufficient 或 degraded；challenge 必须包含修正版 claim 和独立 citation；
- **Resolver** 是确定性程序，不是第三个 Agent。它只根据结构化 proposal、audit 和最多一次 Builder
  response 提交逐事实 Resolution。

系统使用 at-least-once 投递，因此允许任务被重复领取，但不允许同一个 requirement 被重复裁决。

## 2. 两个共享平面

| 平面 | 保存什么 | 不保存什么 |
|---|---|---|
| Evidence Index | 文档版本、chunk、页面、bbox、表格单元格、内容 SHA、计算操作数 | Agent 对话历史 |
| Case Board | Proposal、Audit、Response、Resolution、任务状态、事件顺序和幂等键 | PDF 正文副本、隐藏推理 |

每个 case 在创建时固定 `index_id`。事件、任务和所有 Evidence Reference 都必须使用同一 index；
索引不一致会在写入前失败，而不是被静默解释成当前版本的证据。

## 3. 事件与任务

```text
builder_proposal_submitted
  └─ audit_claim → claim_auditor
       ├─ blind_audit_submitted(corroborate/degraded)
       │    └─ resolve_claim → resolver
       └─ auditor_challenge_raised(challenge/insufficient)
            └─ respond_to_dispute → evidence_builder
                 └─ builder_response_submitted
                      └─ resolve_claim → resolver

resolution_committed
  └─ case_completed（Controller 确认所有 requirement 均已 Resolution）
```

任务消息只携带以下指针：

```json
{
  "proposal_event_id": "...",
  "audit_event_id": "...",
  "response_event_id": "..."
}
```

worker 根据指针读取 Case Board，再根据事件中的 Evidence Reference 访问固定 Evidence Index。这样
高并发下不会在消息队列复制大段证据，也不会让 Agent 2 继承 Agent 1 的上下文偏见。

## 4. 并发与故障语义

### 原子领取

worker 按 `tenant_id + actor_role` 领取最早可用任务。领取过程在事务内把任务从 `queued` 改为
`leased`，记录 `lease_owner`、`lease_until` 和 `attempts`，多个 worker 不会同时获得同一有效租约。

### 心跳与重领

模型或工具调用可能超过初始 lease。活跃 worker 定期续租；worker 崩溃后不再续租，任务到期后由
其他 worker 重领。超过 `max_attempts` 的任务进入 `dead_letter`，不会无限重试。

### 幂等提交

事件使用 tenant 范围内唯一的 idempotency key。worker 写完事件但在确认任务前崩溃时，新 worker
会重新计算并使用相同任务结果键提交；Case Board 返回原事件，不会追加第二份 Resolution。

### 崩溃窗口补偿

“事件已写入、下游任务尚未创建”无法仅靠任务确认解决。reconciler 重放 case 的 append-only 事件，
用确定性的 `route:<event_id>:<task_type>` 键补建缺失任务。重复运行 reconciler 仍只得到同一任务。

### 状态冲突

每次事件写入携带预期 `case_version`。并发写入只有一个版本获胜，其余调用读取新版本后重试。
`claim_resolution_guards` 对 `tenant + case + requirement` 建唯一约束，阻止竞争 Resolver 双写。

## 5. 单机实验结果

执行：

```bash
uv run python scripts/run_dual_agent_queue_concurrency.py --cases 100 --workers 16
```

当前随仓报告：

- 100 个 case、16 个 worker；
- 200 次重复 Proposal 提交只产生 100 个 Proposal 事件；
- 225/225 个任务完成；
- 425 个事件保持连续顺序；
- 故意制造首轮 worker 崩溃和 0.2 秒短 lease 换手；
- 重复 Resolution、跨 index、事件断序、任务正文泄漏均为 0。

报告：[`reports/agent/dual-agent-queue-concurrency.json`](../../reports/agent/dual-agent-queue-concurrency.json)。

该结果只证明 SQLite WAL 单节点原型在 at-least-once 投递下保持协议不变量，不代表生产吞吐，也
不证明 Agent 答案质量。答案质量由独立的正常集、fault 和新 holdout 配对实验判断。

## 6. 生产部署映射

| 原型 | 多副本部署建议 | 必须保留的语义 |
|---|---|---|
| SQLite Case Board | PostgreSQL | 事件顺序、唯一幂等键、requirement Resolution 唯一约束 |
| SQLite 任务表 | Redis Streams、RabbitMQ、Kafka 或云队列 | at-least-once、lease/visibility timeout、重试和 dead letter |
| 本地 Evidence Index | 版本化对象存储 + 检索服务 | immutable `index_id`、chunk SHA、页码/bbox provenance |
| 进程内 reconciler | 定时任务或独立 controller service | 事件重放与确定性 route key |

不应把 Evidence Index 正文塞入消息队列。队列是协调平面，Index 是共享数据平面；两者分离才能
控制消息大小、避免证据版本漂移，并允许 Agent worker 独立扩缩容。

## 7. 当前接入状态

核心协议位于：

- `src/findoc_rag/agent_collaboration.py`：模型契约、Case Board、任务租约与 Resolver；
- `src/findoc_rag/agent_orchestration.py`：事件路由、worker 提交和 reconciler；
- `src/findoc_rag/independent_auditor.py`：Blind Auditor 独立取证；
- `src/findoc_rag/builder_response.py`：Builder 一次回应与非破坏投影。

当前网页和 `/v1/query` 仍使用旧的在线主 Agent + 风险 Verifier 路径。新 Case Board 已用于真实
模型实验和并发压测，但尚未设为在线默认；在新的预注册 holdout 证明 `fixed > regressed` 之前，
Resolver 的自动修正保持关闭。

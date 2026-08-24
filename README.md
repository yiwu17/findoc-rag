# FinDoc Agent

[![CI](https://github.com/pengruoxin/findoc-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/pengruoxin/findoc-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

面向中文上市公司年报的证据优先双 Agent 系统。上传原生或扫描 PDF 后，它可以执行检索问答、
跨文档比较、表格抽取和带来源计算，并把每个结论绑定到原始页码、版面坐标、引用与内容哈希。

- **Agent 1 · Evidence Builder**：拆解原子事实，调用检索、页面、表格和 Decimal 计算工具，输出
  结构化事实账本；
- **Agent 2 · Claim Auditor**：不读取 Agent 1 的推理过程，围绕同一 requirement 独立重新取证，
  检查主体、年份、口径、单位、正负号和引用，并提交可直接采用的修正版 claim；
- **确定性控制层**：用 Case Board、Evidence Index、Resolver 和本地证据门禁约束两者。Agent
  身份本身没有裁决权，修正必须携带独立证据。

两个 Agent 不靠共享聊天记录协作。它们通过持久化 Case Board 交换事件 ID，通过固定版本的
Evidence Index 共享证据；证据不足时系统拒答、保留原结论或转人工，而不是让模型继续辩论。

![FinDoc Agent 证据工作台：答案、引用和可阅读证据](docs/assets/workspace-answer-light.png)

## 可以完成什么

| 任务 | 示例 | 系统行为 |
|---|---|---|
| 文档问答 | “贵州茅台 2024 年营业收入是多少？” | 检索相关段落，生成带页码引用的答案 |
| 跨文档比较 | “比较海尔智家和长江电力 2024 年营业收入” | 规划多个检索目标，分别取证后再比较 |
| 精确抽取 | “累计折旧期末余额合计是多少？” | 检查表头、行名、数值、单位和单元格坐标 |
| 带来源计算 | “计算营业收入同比增长率” | 从证据提取操作数，由本地 Decimal 工具计算 |
| 安全拒答 | “预测 2026 年全年营业收入” | 区分文档事实与预测，缺少证据时不猜测 |

所有任务最终都必须通过本地证据门禁。模型不能自行伪造引用、跳过工具校验或把人工修正冒充
自动成功。

## 三分钟体验

需要 Docker Engine 或 Docker Desktop，并启用 Compose：

```bash
git clone https://github.com/pengruoxin/findoc-rag.git
cd findoc-rag
docker compose up --build
```

打开 `http://127.0.0.1:8000`。镜像会构建一个最小演示索引，并通过 Docker volume 保留上传
文档、索引、任务轨迹和人工审核记录。

### 不输入 Key 时

- 浏览内置演示索引；
- 上传原生或扫描 PDF，并运行本地解析、OCR 和建索引；
- 检索原始证据，查看页码、章节、原文和防篡改信息。

### 输入 DeepSeek Key 后

- 生成自然语言答案；
- 运行对比、抽取和计算 Agent；
- 对高风险抽取按需启用当前在线 Evidence Verifier；
- 处理需要人工确认的审核任务。

Key 只保存在当前浏览器标签页内存中，并以请求头转发给服务；刷新页面即清除，服务端不会把
它写入配置文件或任务轨迹。

当前网页/API 默认仍使用稳定的“主 Agent + 风险 Verifier”在线路径。新的 Evidence Builder / Blind
Claim Auditor / Case Board 闭环已经完成真实模型实验和并发协议验证，但暂未设为在线默认路径；
可通过下文的实验命令复现。README 会明确区分这两条路径，不把实验编排冒充成已上线功能。

### 推荐体验路径

1. 在右上角确认服务状态；
2. 上传一份 PDF，等待解析与索引完成；
3. 如需 Agent 能力，在“模型”面板输入 DeepSeek Key；
4. 选择快速问答、对比分析、精确抽取或计算核验；
5. 点击答案中的引用，核对右侧证据卡片；
6. 展开“技术详情”时再查看 chunk ID、坐标和 SHA-256。

## 双 Agent 如何协作

```mermaid
flowchart TD
    U[用户问题] --> C[Controller：拆解 requirements]
    C --> B[Agent 1：Evidence Builder]
    B --> T[检索 / 页面 / 表格 / Decimal 工具]
    T --> I[(固定版本 Evidence Index)]
    B --> P[Builder Proposal + 事实账本]
    P --> CB[(Case Board 事件流)]
    CB --> Q[audit_claim 租约任务]
    Q --> A[Agent 2：Blind Claim Auditor]
    A --> I
    A --> AU[独立 claim + citation + decision]
    AU --> CB
    CB --> D{是否存在真实证据冲突}
    D -- 否 --> R[确定性 Resolver]
    D -- 是 --> BR[Agent 1 一次结构化回应]
    BR --> CB
    CB --> R
    R --> O[逐事实 Resolution / unresolved]
    O --> G[本地证据门禁与最终答案]
```

高并发时，每个角色由多个 worker 横向消费任务。任务按 tenant 和角色隔离，使用 lease、心跳续租、
重试、dead letter 和幂等键；worker 在写完事件后崩溃也不会生成第二份 Resolution。消息只传
`proposal_event_id / audit_event_id / response_event_id`，证据正文仍从 pinned Evidence Index 读取。
reconciler 会通过事件重放补建在崩溃窗口中漏发的下游任务。

这不是让两个模型无限对话：Auditor 只独立审一次，Builder 最多回应一次，最终由确定性 Resolver
收敛。完整的状态、并发语义和生产映射见
[双 Agent 协作架构](docs/architecture/dual-agent-collaboration.md)。

## 核心实现

- **自适应 PDF 路由**：优先使用可靠文字层，只对缺失或退化页面运行 RapidOCR；常规 OCR
  失败时，仅重试问题页面，并可通过红色通道降低印章干扰。
- **保留版面的 Document IR**：记录 page、block、line、span、字体、旋转和 bbox，使表格
  行列关系、跨页边界与引用区域可以被验证，而不是只留下线性文本。
- **Proof-carrying 事实账本**：Builder 按 requirement 输出 claim、页码、chunk、内容哈希、计算式
  和置信度，而不是只输出一段无法局部验证的自然语言。
- **Blind 独立审计**：Auditor 不接收 Builder claim 或推理轨迹，独立检索后才比较；challenge
  必须附修正版 claim 和 citation，不能只有接受、拒答、转人工三个按钮。
- **事件驱动协作**：append-only Case Board、乐观版本、幂等任务、租约重领和确定性 Resolver
  支持多个 Agent worker 并发协作，同时避免重复修复、跨租户和跨索引污染。
- **索引绑定的证据**：答案引用会重新解析到当前 `index_id`，并校验 chunk 内容哈希，避免
  索引更新后继续展示失效证据。

更完整的任务、工具和停止条件见[Agent 任务说明](docs/agent-tasks-zh.md)。
双 Agent 的事务化 Case Board、并发故障注入和 shadow 结果见
[双 Agent Case Board 实验](docs/evaluation/agent-collaboration-experiment-zh.md)。

## 当前评测结论

首页只展示当前代码真正支持的主结论。不同数据集、不同 Gold 成熟度和不同运行方式不做横向
拼接；历史实验与逐阶段消融统一放在[当前基线与指标口径](docs/evaluation/baseline-zh.md)。

| 实验 | 评测范围 | 相对变化 | 证据 |
|---|---|---:|---|
| 单 Agent 冻结基线 | `agent-hard-v3 frozen_test`，48 题，Gold 已逐题人工核验 | 作为配对变化基线 | [单 Agent 原始报告](reports/agent/agent-hard-v3-frozen-single-agent.json) |
| 旧 Verifier 配对消融 | 同一批主 Agent 轨迹 | 整例通过率 **下降 3.1%**，事实准确率 **下降 5.2%**，模型成本 **增加 18.9%** | [冻结发布审计](reports/validation/agent-hard-v3-frozen-release.json) |
| 新双 Agent 正常集 | Blind Auditor + 冲突过滤 + Builder 一次回应 | 相对 Builder 基线持平 | [正常集闭环报告](reports/agent/agent-hard-v3-builder-response-resolution-filtered-v2.json) |
| 新双 Agent 修复实验 | blind audit 后注入 claim-only 数值错误 | 错误 case 恢复到注错前结果 | [Fault 报告](reports/agent/agent-hard-v3-dual-agent-repair-faults-v2.json) |
| 高并发通信 | 100 case、16 worker、重复提交与 worker 崩溃 | 任务完成数无下降，状态错误无增加 | [并发报告](reports/agent/dual-agent-queue-concurrency.json) |
| 扫描表结构恢复 | 官方零文本层扫描开发集 | 相对直接行列结构基线，结构召回 **提升 41.7%** | [PDF Hard v2 报告](docs/evaluation/pdf-hard-v2-stage7-results-zh.md) |
| 坐标级表格重建 | 五类表型 | 相对初版坐标恢复，恢复率 **提升 67.4%** | [表格几何证明报告](docs/evaluation/agent-p4g-table-cell-geometry-proof-log-zh.md) |
| 高重叠风险门禁 | 故障注入案例 | 相对旧门禁，unsafe answer 数量 **下降 88.9%** | [风险门禁报告](docs/evaluation/agent-p4d-high-overlap-risk-log-zh.md) |

完整实验链见[双 Agent Case Board 实验](docs/evaluation/agent-collaboration-experiment-zh.md)。

## 本地组件与模型调用

| 环节 | 默认实现 | 是否调用远程模型 |
|---|---|---:|
| 原生 PDF 解析 | PyMuPDF | 否 |
| 扫描页 OCR | RapidOCR + ONNX Runtime | 否 |
| 关键词检索 | BM25 | 否 |
| 向量检索与重排 | multilingual-e5-small、bge-reranker-v2-m3，可选 | 否，首次使用需下载模型 |
| 表格结构、证据坐标与计算 | 本地几何规则与 Decimal 工具 | 否 |
| 快速问答生成与查询改写 | `deepseek-chat` | 是 |
| Evidence Builder 工具调用 | `deepseek-v4-flash`，可配置 | 是 |
| Blind Claim Auditor | 与 Builder 共用 provider credential 和模型配置，但使用独立上下文 | 是，仅被路由的事实 |
| Case Board / Resolver / 数值兼容过滤 | SQLite WAL + 本地确定性代码 | 否 |

模型不会接收整份 PDF，只接收完成当前任务所需的有界证据。旧 Verifier 配对中，远程请求总数
从 112 增至 135，增加 20.5%；input token 从 395,817 增至 477,087，增加 20.5%；output token
从 43,762 增至 48,820，增加 11.6%；总 token 从 439,579 增至 525,907，增加 19.6%。对应模型
成本增加 18.9%、平均延迟增加 12.3%，整例通过率下降 3.1%。成本不含 OCR、向量模型、存储与
网络基础设施。

## 本地开发

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)：

```bash
uv sync --extra dev --extra api --extra ocr
uv run pytest -q
uv run ruff check .
uv run python scripts/build_demo_index.py
```

macOS 或 Linux：

```bash
export FINDOC_RAG_INDEX_DIR=data/indexes/demo
export FINDOC_RAG_INGESTION_ENABLED=true
uv run findoc-rag serve
```

Windows PowerShell：

```powershell
$env:FINDOC_RAG_INDEX_DIR = "data/indexes/demo"
$env:FINDOC_RAG_INGESTION_ENABLED = "true"
uv run findoc-rag serve
```

需要向量检索时再安装可选依赖：

```bash
uv sync --extra dense
```

## 复现评测

测试和无需远程模型的 PDF 专项可以直接运行：

```bash
uv run pytest -q
uv run ruff check .
uv run python scripts/evaluate_pdf_hard_v2_genuine_scans.py
uv run python scripts/evaluate_pdf_hard_v2_adaptive_ocr.py
uv run python scripts/summarize_pdf_hard_v2_improvements.py
```

双 Agent 的状态机、租约队列和故障注入也不需要远程模型：

```bash
uv run pytest tests/test_agent_collaboration.py tests/test_agent_orchestration.py -q
uv run python scripts/run_agent_collaboration_concurrency.py --cases 100 --workers 16
uv run python scripts/run_dual_agent_queue_concurrency.py --cases 100 --workers 16
uv run python scripts/evaluate_independent_auditor_retrieval.py
```

最后一个命令只验证 Blind Auditor 的独立检索路径，不产生模型调用。真实 Auditor、Builder Response
和 fault repair 报告已经随仓保存；重新发起模型实验会产生费用，并要求通过环境变量提供 Key。

已有 Agent 轨迹可以使用本地评分器重新计分，不会产生新的模型调用：

```bash
uv run python scripts/evaluate_agent_hard.py \
  --dataset data/evaluation/agent-hard-v3-calibration.json \
  --rescore-from reports/agent/agent-hard-v3-calibration-deepseek-baseline.json \
  --output reports/local/agent-hard-v3-calibration-rescored.json
```

冻结集发布审计可离线复现；它会校验逐题人工核验账本、报告完整性、索引身份和 prompt
revision，任一门禁不满足时 `--require-ready` 返回非零状态：

```bash
uv run python scripts/audit_agent_frozen_release.py --require-ready
```

重新运行真实 DeepSeek Agent 评测需要先准备 `benchmark-v3` 索引并配置 Key。数据版本、索引
指纹、运行范围和结果解释以[当前基线](docs/evaluation/baseline-zh.md)为准。

## 部署边界

Docker Compose 默认只把服务绑定到 `127.0.0.1`。服务已提供可选的 bearer token 哈希认证、租户
隔离、滑动窗口限流、持久化上传队列、重试与取消；这些能力默认关闭。如需公网部署，仍需要：

启用认证时，在配置的 `[security]` 中将 `enabled` 设为 `true`，并把 token 的 SHA-256 摘要按
tenant ID 写入 `api_key_sha256_by_tenant`；客户端使用 `Authorization: Bearer <token>`。服务端
不保存明文 token。完整字段见 [`configs/findoc-rag.example.toml`](configs/findoc-rag.example.toml)。

- 在前端增加 HTTPS 反向代理，并启用内置认证与适当的上传大小限制；
- 持久化 `/app/data/runtime`，否则上传索引、任务轨迹与审核记录会随容器删除；
- 限制受信任的模型供应商地址，避免把请求级 Key 转发到非预期主机；
- 当前 Case Board 使用 SQLite WAL，适合单机演示和协议验证，不是分布式任务平台；多副本部署应
  保留事件、幂等、lease 和 pinned-index 语义，把状态存储换成 PostgreSQL，把通知换成 Redis
  Streams、RabbitMQ、Kafka 或云队列，并使用共享限流存储。

## 代码导航

| 路径 | 作用 |
|---|---|
| `src/findoc_rag/documents/` | PDF 解析、OCR、版面几何与路由 |
| `src/findoc_rag/deepseek_agent.py` | DeepSeek 工具调用 Agent 与受控工具协议 |
| `src/findoc_rag/independent_auditor.py` | Blind Claim Auditor 请求协议、独立检索与模型输出 |
| `src/findoc_rag/builder_response.py` | Builder 一次结构化回应与非破坏投影 |
| `src/findoc_rag/agent_collaboration.py` | Case Board 事件、事实协议、租约队列与确定性 Resolver |
| `src/findoc_rag/agent_orchestration.py` | 事件到任务的双 Agent 编排与崩溃补偿 |
| `src/findoc_rag/evidence_verifier.py` | 旧在线风险 Verifier；保留作历史基线和 UI 默认路径 |
| `src/findoc_rag/table_cell_proof.py` | 表格单元格与区域级证明 |
| `src/findoc_rag/api.py` | FastAPI、上传、查询、Agent 与人工审核接口 |
| `docs/ui/` | 无构建步骤的网页工作台 |
| `data/evaluation/` | 固定评测集、来源清单与版本指纹 |
| `reports/` | 已运行实验和逐项评分结果 |
| `tests/` | 单元、契约和回归测试 |

## 文档

- [当前基线与指标口径](docs/evaluation/baseline-zh.md)
- [Agent 任务、工具与命令](docs/agent-tasks-zh.md)
- [双 Agent 冻结基线与面试口径](docs/interview/dual-agent-frozen-baseline-zh.md)
- [双 Agent 协作与高并发架构](docs/architecture/dual-agent-collaboration.md)
- [双 Agent Case Board 完整实验链](docs/evaluation/agent-collaboration-experiment-zh.md)
- [总体路线图](docs/roadmap-zh.md)
- [评测规则](docs/evaluation/benchmark-and-metrics-zh.md)
- [实验结论索引](docs/evaluation/experiment-summaries.md)
- [完整文档索引](docs/README.md)

## License

本项目采用 [MIT License](./LICENSE)。

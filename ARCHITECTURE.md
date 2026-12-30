# 架构（ARCHITECTURE）

## 设计目标

1. **工具调用不叠加延迟，但不牺牲顺序正确性** —— 依赖分析先于并发。
2. **横切关注点有唯一入口** —— 权限、Hook、审计、追踪都挂在同一个执行路径上，
   新增工具或新增调用方无法绕过。
3. **状态在磁盘上，进程随时可死** —— 会话、索引、审计、追踪都是落盘且可恢复的。
4. **模型与网络是外部事实，不是假设** —— 上下文窗口、分词器、provider 全部显式解析，
   未知即报错，不猜。
5. **可离线复现** —— 内置 `mock` provider，使全部演示与集成测试无网络、无密钥。

---

## 模块地图

```
src/vela/
├── models.py                模型目录：context_window / max_output / encoding / 价格
├── errors.py                异常体系（VelaError 为唯一用户可见根）
├── util/                    时间、ID、JSONL、路径规范化、密钥脱敏
├── events/                  事件模型 + 异步总线 + JSONL 追踪写入
├── config/                  分层配置（默认 → TOML → .env → VELA_*）
├── tokens/                  TokenCounter 抽象 + tiktoken 后端 + 校准回退 + 注册表
├── llm/                     provider 协议、注册表、SSE 解析、三个实现、消息格式转换
├── tools/                   工具协议、access 声明、注册表、内置工具（含 spawn_agent）
├── permissions/             shell 解析、路径域、capability、策略、审批、回归语料
├── hooks/                   Hook 协议、管线、审计（哈希链）、命令守卫
├── agent/                   上下文、调度器、执行器、循环、runner
├── context_engine/          预算分析、工具结果截断、压缩
├── session/                 会话模型、文件存储、SQLite 索引、管理器
├── mcp/                     MCP 协议、stdio 客户端、工具适配、stdio 服务端
├── daemon/                  常驻服务：协议、服务端、客户端
├── tui/                     Textual 终端界面（可选依赖）
├── tracing/                 追踪记录与渲染
└── cli/                     run/chat/resume/sessions/tokens/trace/mcp/serve/client/tui/doctor
```

依赖方向是单向的：`cli → {agent, mcp, daemon, tui} → {llm, tools, permissions, hooks, session, context_engine} → {tokens, models, util}`。
`agent/` 之下没有任何模块读取配置或文件系统位置，这让循环与调度可以脱离环境测试。
`daemon/` 与 `tui/` 只依赖 `agent/` 的公开接口，因此新增一个前端不需要改动运行时。

---

## 一次 run 的时序

```
CLI / 库调用
   │
   ├─ load_config()                     分层配置 + 严格校验 + 派生路径
   ├─ ProviderRegistry.resolve()        provider(kind/endpoint) + model(window/encoding)
   ├─ TokenCounterRegistry.for_spec()   真实分词器，必要时降级并记录原因
   ├─ SessionManager.resume()/create()  磁盘 meta + 索引 + transcript
   ├─ PermissionPolicy + PermissionManager
   ├─ HookManager(audit, guard) + attach(bus)
   ├─ TraceRecorder.attach(bus)         traces/<run_id>.jsonl
   │
   └─ AgentLoop.run(context)
         for step in 1..max_steps:
           ├─ 预估 token；超过窗口 → failed(context_overflow)，不发请求
           ├─ provider.complete(streaming) → LlmToken 事件
           ├─ 追加 assistant 消息（thinking 块原样保留）
           ├─ 若 tool_use:
           │    ├─ registry.access_for(each call)         读/写/exclusive/opaque
           │    ├─ plan_schedule(calls, accesses)          贪心最早可容纳批次
           │    ├─ publish tools.planned(batches, conflicts)
           │    └─ for batch: execute_batch(concurrent)
           │           └─ 每个调用: pre-hook → 校验 → 权限 → 执行(超时/重试) → post/error hook
           │    └─ 结果按原始调用顺序合并为**一条** user 消息
           ├─ 终止判定：end_turn / max_steps / 错误
           └─ 阈值命中 → Compactor.compact()
         finally:
           ├─ 持久化 transcript（压缩过则整体重写，否则追加切片）
           ├─ SessionManager.finish_run() → meta + index(runs)
           └─ run_end hook + 关闭 trace/provider
```

---

## 关键设计决策

### 1. 工具并发：依赖图 + 受控并发

- 每个工具为**具体参数**声明 `ToolAccess(reads, writes, exclusive, opaque)`。
- `plan_schedule` 使用**贪心最早可容纳批次**：按调用顺序，将调用放入第一个与其中所有成员
  都无冲突的批次。冲突判据：写 ∩（读∪写）非空（含目录/子路径重叠）、exclusive 交集非空、
  任一方 opaque。
- 批次串行、批内并发（`Semaphore(max_tool_concurrency)` + `asyncio.gather`）。
- 结果按 `PlannedCall.index` 回填，与完成顺序无关。
- 每个无法同批的调用都记录 `blocked_by` / `reason`，并以 `tools.planned` 事件落盘 ——
  "为什么这次没并发"永远可回答。

**取舍**：`shell` 声明为 opaque（宁可不并发，也不猜命令副作用）。代价是同 turn 内多条
shell 串行；收益是不会出现 shell 与文件工具并发改写同一路径的隐蔽竞态。

### 2. Hook：有否决权的观察者

- 事件：`pre_tool_use` / `post_tool_use` / `tool_error` / `run_start` / `run_end`
  （会话级事件保留在协议里，供嵌入方使用）。
- 语义：按 `priority` 升序执行；`block` 立即终止管线并阻止调用；`modify` 替换参数且
  **后续 Hook 看到修改后的参数**（因此脱敏 Hook 无法被顺序绕过）。
- 失败隔离：超时或异常 → 记录并以 `fail_closed` 决定"跳过"或"阻断"。
  审计 Hook 挂掉不应同时让执行继续而且失去审计。
- 审计 Hook 的链路：`hash = sha256(prev_hash + canonical_json(record))`，可检测删改；
  同时订阅 `tool.blocked` / `hook.invoked(block)`，保证"被拦下的调用"也有记录。

### 3. 会话：文件是事实，SQLite 是索引

```
~/.vela/
├── sessions.db                     SQLite(WAL)：sessions / runs
└── sessions/<sess-id>/
    ├── meta.json                   原子写（temp + os.replace）
    ├── thread.jsonl                仅追加
    ├── notes.md                    note_save 的落点
    ├── runs/<run-id>/events.jsonl
    └── summary_<ts>.md             压缩产物
```

- `SessionManager` 不持有权威内存状态：`get()` 先查索引，索引缺失/过期则回落到磁盘并修复索引。
- 索引可整表重建（`sessions rebuild` / 空索引时自动触发）。
- 崩溃留下的"孤儿 tool_use"（有调用无结果）在读取时裁掉，否则每次回放都会被 API 拒绝。
- `resume` 对已关闭会话是显式重开，避免"以为续上了"的静默失败。

### 4. 权限：结构化分析而非正则

三层叠加：

1. **语法层**（`shell_parser`）：引号/转义、`; && || |`、`$(…)`/反引号、`${IFS}`、
   `sh|bash|zsh -c`、`pwsh -Command`、`cmd /c`、`eval`、`env/sudo/command/nohup` 解包，
   递归有深度上限。
2. **语义层**（`policy` + `paths` + `capabilities`）：把命令映射为 capability
   （`fs.read:<path>`、`fs.write:<path>`、`proc.exec:<bin>`），路径先展开变量/`~`、
   再词法折叠 `..`、再解析符号链接，最后与工作区根做包含判断；系统目录与凭证库单独判定。
3. **决策层**：硬拒绝（不可批准）→ capability 拒绝 → 动态/未知（`ask`）→ 白名单（`allow`）
   → 默认（交互模式 `ask` / deny 模式 `deny`）。

**审批缓存按 capability 维度**，不是按工具名：批准 `fs.write:/repo/notes.md` 不会连带批准
`fs.write:/etc/passwd`，也不可能连带批准 `proc.exec`。

### 5. Provider 注册表

- provider 决定**协议与端点**，model 决定**窗口、输出上限、分词器、价格**，两者独立解析。
- 内置 `anthropic`（Messages API，SSE）、`openai`（chat/completions，SSE，可指向任意兼容网关）、
  `mock`（脚本回放）；默认配置还带 `dashscope`（阿里云百炼兼容模式，默认模型 `qwen-plus`）。
- 真实链路验证：`scripts/verify_provider_contract.py` 对 `qwen-plus` 做 13 项契约检查
  （流式 tool_calls、usage、成本、错误凭证不重试）；`tests/integration/test_provider_contract.py`
  为 opt-in 版本，默认测试保持离线。
- 未知模型抛 `UnknownModelError` 并提示声明方式，不会静默假定 200k。
- 重试只在**首个 token 之前**发生：已输出后再重试会重复内容。

### 6. 真实分词

- `TokenCounter` 协议 + `tiktoken` 实现 + 校准回退（CJK 按字、ASCII 按 4.6 字符/token）。
- 计数覆盖 system、messages（含 `tool_use`/`tool_result`/图片块）、tool schema。
- `context_pct` 用模型真实窗口；压缩收益用同一计数器度量，收益不足则放弃压缩。

---

## 扩展面：子代理、MCP、常驻服务、终端 UI

这四项都不改动 `agent/` 之下的运行时，各自只消费公开接口。

### 7. 子代理

- `spawn_agent` 由 runner 注入（`SpawnHandler`），因此工具层不依赖 `AgentRunner`，也不产生循环导入。
- 子代理共享 provider 注册表、session store 和事件总线，但**不共享上下文**：父会话内容必须显式写入
  `context` 参数。
- 三重约束：`subagent.max_depth`（递归深度）、`max_steps`（子代理步数上限）、
  `max_parallel`（单个父代理的子任务并发）。深度到顶时工具不再暴露，而不是运行时才发现。
- 失败（超步数、provider 报错）以 `is_error` 的工具结果返回，父代理继续决策。
- 访问声明为 opaque：子代理可能碰到任何资源，调度器不得基于"只读"假设并发。

### 8. MCP 客户端与服务端

- **客户端**：`McpClient` 为每个服务器起一个子进程，写 stdin、读 stdout，按 JSON-RPC `id`
  把响应分发给等待中的 future；进程退出时把所有 pending 请求以 stderr 尾部作为原因失败掉。
  协议层（`protocol.py`）只做 framing 与错误码，便于单测。
- **工具适配**：`build_mcp_tool()` 动态生成 `BaseTool` 子类，名称规范化为
  `mcp__<server>__<tool>`（provider 只接受 `[A-Za-z0-9_-]{1,64}`），原始名称单独保存用于调用。
  访问声明为 opaque。
- **服务端**：`vela mcp serve` 复用 `ToolExecutor`，因此 Hook、审计与权限策略对远端调用同样生效。
  stdio 上没有交互通道，`DenyAllAsker` 会把"需要批准"的调用变成明确的 error result；
  需要无人值守时把 `permissions.mode` 设为 `allow`，这是显式选择而非默认。
- 默认只暴露只读工具（`read_file`/`list_dir`/`glob_files`/`grep_files`），写操作需显式 `--tools`。

### 9. 常驻服务

- 传输：`127.0.0.1` 上的 TCP + 换行分隔 JSON；每帧带 `id`，一个连接上一次只处理一个请求。
- 鉴权：`vela serve` 生成随机 token，写入 `~/.vela/daemon.json`（尽力 `chmod 600`），
  每个请求必须携带；比较用 `hmac.compare_digest`。
- 并发：全局 `Semaphore(max_concurrent_runs)`，叠加**每会话一把锁**——同一 session 的并发 run
  会串行，否则 transcript 会交错成不可读状态。
- 流式：run 过程中发送 `{"id", "event": {"type": "token"}}` 帧，结束后才发最终 `result`/`error`。
- 无状态：会话在磁盘上，daemon 重启后客户端仍能按 id 继续（与 CLI 的 resume 同一条路径）。

### 10. 终端 UI

- `VelaApp` 只依赖 `AgentRunner`：提交一行 → `runner.run(..., on_token=...)`，与 CLI 完全同路径。
- 审批：`TuiAsker` 把一个 future 和 `push_screen` 的回调桥接起来，
  权限层只看到 `ask() -> str`，对 Textual 无感知。
- 流式渲染用固定间隔刷新（50 ms），token 回调只追加缓冲，避免每个 chunk 触发一次布局。
- Textual 是可选 extra：未安装时 `vela tui` 直接给出安装提示，运行时与其余 CLI 不受影响。

---

## 范围说明

<a id="scope-boundaries"></a>

已包含：核心运行时、子代理、MCP 双向接入、常驻服务、终端 UI。

仍在范围外：

| 能力 | 决定 |
| --- | --- |
| 多租户鉴权 | daemon 目前是"本机单用户"模型：loopback + 文件权限 + token；跨用户隔离需要额外的身份层 |
| Web UI | 终端 UI 已覆盖交互场景；Web 端需要独立的前后端与部署形态 |
| 沙箱执行 | `shell` 直接在宿主机运行。权限层是策略与审计，隔离应交给容器 / 独立用户 / seccomp |

前两项是产品化工作，第三项属于部署层——把它们混进运行时只会让边界更模糊。

---

## 不变量

1. 任何工具调用都经过 `ToolExecutor.execute`：`pre-hook → validate → permission → invoke → post/error hook`。
2. 一个 turn 的工具结果**永远**聚合成一条 user 消息，顺序等于模型请求顺序。
3. `thread.jsonl` 只追加；压缩是"备份 + 重写"，不是就地编辑。
4. 金额/窗口/分词三者都来自 `ModelSpec`，不在业务代码里出现常量。
5. 事件订阅者抛异常不影响 run（`EventBus` 隔离），Hook 抛异常按 `fail_closed` 策略处理。
6. 审计文件可独立校验（`verify_audit_log`），不依赖数据库。
7. 无论入口是 CLI、daemon、MCP 服务端还是 TUI，工具调用都经过同一个 `ToolExecutor`；
   新增前端只能改变"谁发起"，不能改变"如何被治理"。

---

## 扩展点

```python
# 自定义 provider 协议
from vela.llm.registry import register_provider_kind
register_provider_kind("my-gateway", my_builder)

# 自定义工具
class MyTool(BaseTool):
    name = "my_tool"
    def access(self, params, ctx) -> ToolAccess: ...
    async def invoke(self, params, ctx) -> ToolResult: ...

# 自定义 Hook
class MyHook(BaseHook):
    events = frozenset({HookEvent.PRE_TOOL_USE})
    priority = 15
    async def __call__(self, context: HookContext) -> HookOutcome | None: ...

# 接入新的 MCP 服务器：只改配置，无需代码
# [mcp.servers.jira]
# command = "npx"
# args = ["-y", "@acme/jira-mcp"]

# 把运行时暴露给别的 MCP 客户端（默认只读工具集，可自定义）
# vela mcp serve --tools read_file,list_dir
```

配置侧接：`[llm.providers.<name>]`、`[llm.models.<id>]`、`[hooks] audit_path=...`、
`[subagent] max_depth=...`、`[mcp.servers.<name>]`、`[daemon] port=...`、
`[permissions] workspace_roots=[...]`，全部有严格校验（未知键直接报错）。


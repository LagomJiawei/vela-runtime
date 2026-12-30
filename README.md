# vela-runtime

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

[English](README.en.md) | **简体中文**

一个 Python Agent 运行时：**工具调用按依赖关系并发**、**有真正的 Hook 管线**、
**会话可跨进程恢复**、**权限经得起 shell 绕过**、**多 provider + 真实分词**，
并提供**子代理、MCP（双向）、常驻服务与终端 UI**。

> **定位**：这个项目面向「AI 平台 / Agent 基础设施」方向，目的是把运行时的不变量
> （工具调用治理、状态持久化、权限与审计、故障隔离）做到**可验证**，而不是再封装
> 一层现成框架。它不打算替代 LangGraph、OpenAI Agents SDK 或 Claude Agent SDK ——
> 相对这些框架，它拿得出的是可复现的证据：每条设计声明都对应一条测试或一个基准脚本。
> 真实模型链路见下方「接真实模型」，离线证据见 [BENCHMARKS.md](BENCHMARKS.md)。

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"   # Windows
python -m pytest -q
```

---

## 核心能力与实测结果

| 能力 | 做法 | 可量化证据 |
| --- | --- | --- |
| **工具并发执行** | 工具声明读写集 → 冲突图 → 贪心分批；批内受控并发，结果按原调用顺序回填 | 5 个 200 ms 独立工具：**串行 1029.5 ms → 并发 204.1 ms（5.04×）**，调度开销 4.1 ms |
| **可阻断的 Hook 管线** | `pre_tool_use` / `post_tool_use` / `tool_error` / `run_*`；可阻断、可改参、失败隔离 | `mode=allow` 下 `rm -rf /` 被 guard hook 拦下，工作区文件完好；审计 **5 条记录、哈希链校验通过** |
| **会话持久化与恢复** | 文件为事实源（`meta.json` + `thread.jsonl`）+ SQLite 索引（可重建） | 两个独立进程：pid 10492 创建，pid 14280 恢复，**重启后 4 条消息完整、顺序正确** |
| **命令级权限校验** | shell 语法解析（引号/管道/子 shell/解释器解包/`${IFS}`）+ 路径规范化（变量、`..`、符号链接）+ capability 白名单 | **41 条绕过用例 41 通过**：31 `deny` / 6 `ask` / 4 `allow` |
| **多 provider 与显式模型元数据** | provider 注册表 + 模型目录（窗口/输出上限/分词器/价格），未知模型显式报错 | `gpt-4o`=128k、`gpt-4.1`=1047k、`deepseek-chat`=64k 可在同一会话内切换；未知模型抛 `UnknownModelError` |
| **真实分词** | tiktoken 计数 + 校准回退，覆盖 system/消息块/tool schema | 中文语料：**`len//4` 平均误差 70.6% → 校准估算 6.9%**；总体 49.0% → 14.8% |
| **真实 provider 链路** | 阿里云百炼（DashScope 兼容模式）`qwen-plus`：非流式 / 流式 / 流式 tool_calls 拼装 / 端到端 run | 契约检查 **13/13 通过**：首 token 292 ms；端到端 2 步、2 次真实工具调用、2.5 s、**$0.0013**；错误 key 189 ms 内 401 且不重试 |

完整方法、原始数据与局限见 [BENCHMARKS.md](BENCHMARKS.md)，模块地图与设计取舍见
[ARCHITECTURE.md](ARCHITECTURE.md)。

### 子代理、MCP 与常驻服务

- **子代理**：`spawn_agent` 在独立上下文和独立 session 中运行，受 `subagent.max_depth`、
  `max_steps`、`max_parallel` 三重约束；子代理失败以工具错误返回，父代理可继续。
- **MCP 客户端**：每个服务器一个子进程，按消息 id 多路复用；进程死亡时用 stderr 尾部说明原因。
  远端工具名规范化为 `mcp__<server>__<tool>`，访问声明为 opaque，不参与并发。
- **MCP 服务端**：`vela mcp serve` 复用同一个执行器，因此 Hook、审计与权限策略对远端调用同样生效；
  stdio 没有交互通道，需要批准的操作会被直接拒绝，而不是猜测放行。
- **常驻服务**：`vela serve` 只监听 `127.0.0.1`，访问令牌写入 `~/.vela/daemon.json`；
  会话在磁盘上，重启后 `vela client` 仍可继续；同一会话的并发 run 会串行化。
- **终端 UI**：Textual 是可选依赖，流式输出、状态栏与审批弹窗都走同一条 runner 路径。

---

## 快速开始

### 离线跑一遍（不需要 API key）

内置 `mock` provider 会回放脚本化的 assistant 回合，因此演示、集成测试、基准全部可离线复现：

```bash
python scripts/bench_tool_concurrency.py    # 并发 vs 串行
python scripts/demo_session_resume.py       # 跨进程会话恢复
python scripts/demo_hook_audit.py           # 阻断 + 可验证审计
python scripts/verify_permission_bypass.py  # 41 条绕过用例
```

### 接真实模型

```bash
export ANTHROPIC_API_KEY=sk-ant-...
vela doctor                                  # 环境、配置来源、分词器、凭证、审计链
vela run "把 src/ 下的 TODO 汇总成一个清单" --model claude-sonnet-4-5

export OPENAI_API_KEY=sk-...
vela run "解释这个仓库的入口" --provider openai --model gpt-4o

# 阿里云百炼（DashScope 兼容模式）是内置 provider，无需额外 TOML
export DASHSCOPE_API_KEY=sk-...
vela run "解释这个仓库的入口" --provider dashscope --model qwen-plus
python scripts/verify_provider_contract.py   # 13 项真实 provider 契约检查，结果写入 benchmarks/results/
```

### 会话

```bash
vela chat                                    # 多轮，自动落盘
vela sessions list                           # 索引查询
vela sessions show <session-id>              # 元信息 + 最近消息 + 运行记录
vela resume <session-id> "接着上次继续"       # 换一个进程也能继续
vela resume <session-id>                     # 交互式继续
```

### 观测

```bash
vela trace <run-id>                          # 逐条事件
vela trace <run-id> --summary                # 工具耗时、阻断数、token 合计
vela tokens --text "上下文压缩需要准确的 token 计数"   # 三种口径对比
```

每次 run 的 `RunResult.metadata.cost_usd` 按模型目录的单价计算，`vela run` 的摘要行与
`--json` 输出都会带上；目录中未标价的模型返回 `null`，不会伪装成 0。

### 终端 UI、常驻服务与 MCP

```bash
pip install 'vela-runtime[tui]'
vela tui                                     # 流式输出 + 审批弹窗

vela serve --port 0                          # 常驻服务，写 ~/.vela/daemon.json
vela client ping
vela client run "整理今天的构建失败"          # 输出边跑边流
vela client stop

vela mcp list --connect                      # 已配置的服务器与它们的工具
vela mcp call demo echo --args '{"text":"hi"}'
vela mcp serve --tools read_file,list_dir    # 把本运行时暴露给其他 MCP 客户端
```

---

## 配置

优先级：默认值 → `~/.vela/config.toml` → `./.vela/config.toml` → `.env` → `VELA_*` 环境变量。
**未知键会直接报错**，避免 `max_step` 这类拼写错误静默生效。

完整示例见 [`examples/config.toml`](examples/config.toml)：

```toml
[agent]
parallel_tools = "auto"          # auto: 依赖分析决定；off: 严格串行
max_tool_concurrency = 4

[llm]
provider = "anthropic"
default_model = "claude-sonnet-4-5"

[llm.providers.deepseek]         # 任意 OpenAI 兼容网关
kind = "openai"
base_url = "https://api.deepseek.com/v1"
api_key_env = "DEEPSEEK_API_KEY"

[llm.models.internal-model]      # 目录里没有的模型必须显式声明窗口
context_window = 32768
```

常用环境变量：`VELA_HOME`（运行状态根目录）、`VELA_LLM__PROVIDER`、
`VELA_AGENT__MAX_STEPS`、`VELA_PERMISSIONS__MODE`、`VELA_TOKENS__BACKEND`、
`VELA_MOCK_SCRIPT`（离线脚本路径）。双下划线表示配置层级。

---

## 项目结构

```
src/vela/
├── models.py           模型目录（窗口/输出/分词/价格）
├── events/             事件模型、异步总线、JSONL 追踪
├── config/             分层配置与严格校验
├── tokens/             TokenCounter：tiktoken + 校准回退
├── llm/                provider 注册表 + anthropic / openai（含内置 dashscope）/ mock
├── tools/              工具协议、access 声明、内置工具（含 spawn_agent）
├── permissions/        shell 解析、路径域、capability、审批、回归语料
├── hooks/              Hook 管线、哈希链审计、命令守卫
├── agent/              上下文、调度器、执行器、循环、runner
├── context_engine/     预算分析、结果截断、压缩
├── session/            会话模型、文件存储、SQLite 索引
├── mcp/                MCP 客户端、工具适配、stdio 服务端
├── daemon/             常驻服务：协议、服务端、客户端
├── tui/                Textual 终端界面（可选依赖）
└── cli/                run / chat / resume / sessions / tokens / trace / mcp / serve / client / tui / doctor
tests/                  单元 + 集成（循环、runner、CLI、MCP、daemon、TUI、真实 provider 契约 opt-in）
scripts/                基准与演示（产出 benchmarks/results/*.json）
```

---

## 安全模型

三层叠加，任何工具调用都走同一条路径：

1. **Hook（可阻断）** —— 即使 `permissions.mode = allow`，`rm -rf /`、`curl … | sh`、
   `mkfs`、`dd of=/dev/*`、fork bomb 仍被拒绝。
2. **权限（默认拒绝不可证明安全的操作）** —— `bash -c`、`eval`、`$(…)`、未知二进制
   一律 `ask`；审批缓存按 capability（`fs.write:/path`、`proc.exec:git`），
   批准一个路径不会放大到其他路径。
3. **审计（可验证）** —— 每次调用（含被阻断的）写入哈希链日志，
   `verify_audit_log` 能定位被篡改的记录序号。

边界说明：`shell` 仍在**宿主机**执行。权限层是策略与审计，不是沙箱；面对不可信输入，
应叠加容器 / 独立用户 / seccomp，而不是只依赖本层。

---

## 测试与基准

```bash
python -m pytest -q          # 317 passed, 2 skipped
python -m ruff check src tests scripts examples
python -m mypy src tests scripts examples
python scripts/bench_tool_concurrency.py
python scripts/verify_provider_contract.py   # 需要 DASHSCOPE_API_KEY，联网
```

`2 skipped` 是 opt-in 的真实 provider 契约测试
（`tests/integration/test_provider_contract.py`，设置 `VELA_LIVE_CONTRACT=1` 与
`DASHSCOPE_API_KEY` 后才运行；CI 的 `live-contract` job 在配置了 secret 时执行）。
符号链接逃逸用例只在允许创建符号链接的环境（CI 的 Linux runner / 开发者模式）执行。
CI 矩阵为 ubuntu + windows × Python 3.12 / 3.13，见
[`.github/workflows/ci.yml`](.github/workflows/ci.yml)。

基准产物提交在 `benchmarks/results/`，每个文件都带 `generated_at` 与 `platform`，
可直接与本文档数字对照。

---

## 范围说明

已包含：核心运行时（循环、调度、工具、权限、Hook、会话、压缩、追踪、CLI）、子代理、
MCP 双向接入（客户端与服务端）、常驻服务、终端 UI。

仍在范围外：多租户鉴权、Web UI、把 shell 放进容器/虚拟机执行。前两项是产品化工作，
第三项属于部署层——权限层只负责策略与审计，不是沙箱。

---

## 局限

- 依赖分析依赖工具**如实声明** `ToolAccess`；声明错误会导致不该并发的调用并发。
  内置 `shell` 因此一律声明为 opaque。
- 权限判定是静态启发式，图灵完备载荷（如 `python -c "..."`）只能要求人工批准。
- 分词精度以 `cl100k_base` 为真值；对 Anthropic 是代理值（`ModelSpec.approximate_tokens` 标记）。
- 自动压缩默认关闭（`compaction.auto_threshold = 0`），需要显式开启；压缩质量取决于摘要模型。
- 真实 provider 契约只在阿里云百炼 `qwen-plus` 上实测过（13 项，见 BENCHMARKS.md §8）；
  其他 OpenAI 兼容网关走同一实现，但未逐一实测。对 Qwen 的分词估计与官方 `usage` 在
  带工具的请求上偏差 23.1%：`estimated_input_tokens` 只用于预检，上下文占用以 provider
  返回的 usage 为准。

---

## 许可

[Apache License 2.0](LICENSE)，附 [NOTICE](NOTICE)。







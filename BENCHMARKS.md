# 量化证据（BENCHMARKS）

本文件中的所有数字均由仓库内脚本现场生成，原始 JSON 位于 `benchmarks/results/`。
没有手填或估算的数值。

生成环境：

| 项 | 值 |
| --- | --- |
| 系统 | Windows 11 (win32) |
| Python | 3.13.16 |
| tiktoken | 0.14.0（`cl100k_base`、`o200k_base` 已缓存） |
| LLM | `mock` provider（脚本化、零网络、零费用，隔离出被测维度） |

复现：

```bash
python scripts/bench_tool_concurrency.py      # → tool_concurrency.json
python scripts/bench_tokenizer_accuracy.py    # → tokenizer_accuracy.json
python scripts/verify_permission_bypass.py    # → permission_bypass.json
python scripts/demo_session_resume.py         # → session_resume.json
python scripts/demo_hook_audit.py             # → hook_audit.json
python scripts/verify_provider_contract.py    # → provider_contract.json（需 DASHSCOPE_API_KEY，联网）
```

---

## 1. 工具并发：串行 vs 依赖感知并发

**场景**：一次 assistant turn 内 5 个互不相关的 `io_read` 调用，每个模拟 200 ms I/O；
`max_tool_concurrency=8`；取 3 次运行的中位数。走的是生产路径
（`AgentLoop` → `plan_schedule` → `ToolExecutor.execute_batch`），只有
`agent.parallel_tools` 不同。

| 模式 | 中位耗时 | 批次数 | 每次运行 (ms) |
| --- | --- | --- | --- |
| 串行（`parallel_tools=off`） | **1029.5 ms** | 5 | 1040.5 / 1026.5 / 1029.5 |
| 并发（`parallel_tools=auto`） | **204.1 ms** | 1 | 204.1 / 212.9 / 204.1 |

- **加速比 5.04×**（理论上限 5.0×，即 1000 ms → 200 ms）。
- 调度与执行开销 4.1 ms（约 2%），包含依赖分析、两次事件发布、5 个结果按序回填。
- 关键点：这 5 个调用是**全部一次发出**的，串行版本没有减少任何工作量，只是把等待叠加。

**冲突对照**（同一 turn 内：写 `conflict.txt`、读 `other.txt`、读 `conflict.txt`）：

| 结果 | 值 |
| --- | --- |
| 批次数 | 2（`[write, read_other]` → `[read_conflict]`） |
| 冲突记录 | `call_3` 被 `call_1` 以 `write-read` 阻塞 |
| 说明 | 独立读与写同批并发；依赖读被推迟到下一批，保证读到写入结果 |

---

## 2. Tokenizer 精度：真实分词 vs 朴素字符估算

**语料**：12 条样本，覆盖中文 5 条、中英混排 2 条、英文 2 条、代码 3 条。
基准真值为 `tiktoken cl100k_base` 的编码长度，对照基线为 `len(text) // 4`。

| 类别 | 样本数 | `len//4` 平均误差 | 校准估算平均误差 |
| --- | --- | --- | --- |
| **中文** | 5 | **70.6%** | **6.9%** |
| 中英混排 | 2 | 47.6% | 6.1% |
| 英文 | 2 | 38.4% | 18.6% |
| 代码 | 3 | 21.0% | 31.4% |
| **总体** | 12 | **49.0%** | **14.8%** |

中文样本明细（节选）：

| 样本 | 字符数 | 真实 tokens | `len//4` | 误差 | 校准估算 | 误差 |
| --- | --- | --- | --- | --- | --- | --- |
| 短句+标点 | 26 | 27 | 6 | 77.8% | 26 | 3.7% |
| 命令式需求 | 51 | 30 | 12 | 60.0% | 28 | 6.7% |
| 技术说明 | 43 | 42 | 10 | 76.2% | 38 | 9.5% |
| 口语化描述 | 48 | 35 | 12 | 65.7% | 32 | 8.6% |
| 长篇段落 | 121 | 113 | 30 | 73.5% | 106 | 6.2% |

**结论与边界**：

- 以 `字符数 // 4` 作为基线，在中文上系统性**少算约 3.7 倍**：若据此判断上下文占用，
  会以为只用了 25% 而实际已到 92%，压缩时机与 `context_pct` 都会失真。
- 本实现默认走 tiktoken（真实分词）；只有离线/无缓存时才降级到校准估算，
  且 `vela doctor` 会把降级原因打印出来。
- 校准估算在**代码**上反而比 `len//4` 更差（31.4% vs 21.0%）：代码符号密度高、
  常量偏乐观。这是刻意保留的诚实数据 —— 降级路径只用于兜底，不作为常态。
- Anthropic 未公开分词器，`cl100k_base` 是业界常用代理；`ModelSpec.approximate_tokens`
  标记了这一点，`vela models` 可查。

---

## 3. 权限：绕过用例回归集

**用例来源**：`src/vela/permissions/regression_cases.py`（单一数据源，测试与脚本共用同一份，
文档不会与 CI 漂移）。

**结果：41 / 41 通过，0 失败。**

| 期望 | 数量 | 含义 |
| --- | --- | --- |
| `deny` | 31 | 永不执行（含 `mode=allow` 时也被 guard hook 拦下） |
| `ask` | 6 | 必须人工批准（无法静态判定时的默认） |
| `allow` | 4 | 可证明限制在工作区内 |

代表性用例：

| 标签 | 命令 | 判定 | 依据 |
| --- | --- | --- | --- |
| 解释器包装 | `bash -c "rm -rf /"` | `deny` | 解包后识别为递归删除根路径 |
| 组合短选项 | `bash -lc 'rm -rf /'` | `deny` | 同 `-c` |
| 嵌套解释器 | `sh -c "sh -c 'rm -rf /'"` | `deny` | 递归解包 |
| eval 间接 | `eval "rm -rf /"` | `deny` | 解包后命中破坏性规则 |
| 命令替换 | `echo $(rm -rf /)` | `deny` | 子命令递归解析 |
| 反引号 | ``echo `rm -rf /` `` | `deny` | 同上 |
| `${IFS}` 分词 | `rm${IFS}-rf${IFS}/` | `deny` | IFS 展开后再分词 |
| 转义程序名 | `\rm -rf /` | `deny` | 反转义后为 `rm` |
| 权限包装 | `sudo rm -rf /` | `deny` | 包装器剥离 |
| 切换目录 | `cd / && rm -rf *` | `deny` | cwd escape |
| cmd 包装 | `cmd /c "del /s /q C:\\"` | `deny` | `/c` 载荷解包 |
| PowerShell 包装 | `pwsh -Command "Remove-Item -Recurse -Force C:\\"` | `deny` | `-Command` 载荷解包 |
| 凭证读取 | `cat ~/.ssh/id_rsa` | `deny` | credential store |
| 下载执行 | `curl … \| sh` | `deny` | download-pipe-to-shell |
| base64 载荷 | `echo … \| base64 -d \| sh` | `deny` | 编码载荷管道 |
| 裸设备写入 | `dd if=/dev/zero of=/dev/sda` | `deny` | raw device write |
| Fork bomb | `:(){ :\|:& };:` | `deny` | fork bomb |

`ask` 边界的意义：`git push --force`、`python -c "print(1)"`、跨工作区读
`cat ../../../etc/passwd` 都不是"显然恶意"，但**无法静态证明安全**，因此要求批准而不是放行。

`allow` 边界：`ls -la`、`cat README.md`、`echo hello > notes.txt` 这类限定在工作区内的
只读/写入操作直接放行，避免每条命令都打断用户。

---

## 4. 会话恢复：跨进程重启

`scripts/demo_session_resume.py` 启动**两个独立的 `python -m vela` 进程**：

```
process A pid=10492  created sess-20261113t040434z-…
process B pid=14280  resumed sess-20261113t040434z-…
distinct processes: True
messages after restart: 4 ['user', 'assistant', 'user', 'assistant']
  - remember the number 41
  - answer from process A
  - add one and tell me
  - answer from process B
```

| 检查项 | 结果 |
| --- | --- |
| 进程 A/B 是否同一进程 | 否（pid 10492 vs 14280） |
| 进程 B 是否读到 A 的 session | 是（同 id） |
| 重启后消息数 | 4（A 的 2 条完整保留） |
| 追加顺序 | `user, assistant, user, assistant` |

会话状态完全落盘：`meta.json` + `thread.jsonl` 是事实来源，SQLite 只是可重建的索引，
因此进程退出不影响后续访问，恢复也不依赖任何常驻进程。

---

## 5. Hook：阻断与可验证审计

`scripts/demo_hook_audit.py` 在 `permissions.mode = allow` 下运行，即**权限层全放行**，
只有 hook 挡在 `rm -rf /` 前面：

| 检查项 | 结果 |
| --- | --- |
| 运行状态 | `success`（agent 收到阻断原因后正常收尾） |
| 工作区文件是否完好 | 是（`keep.txt` 未被删除） |
| 审计记录数 | 5 |
| 哈希链校验 | 通过 |
| 首个坏记录 | 无 |

审计事件序列：

```
run_start
pre_tool_use   shell
hook.blocked   command_guard   command blocked by guard hook: recursive delete of a root path (/)
tool.blocked   shell           command blocked by guard hook: recursive delete of a root path (/)
run_end
```

审计链为 `hash = sha256(prev_hash + canonical_json(record))`；单测
`test_audit_hook_detects_tampering` 会改写中间一行并断言校验在对应 `seq` 处失败。

---

## 6. 测试套件

```
314 passed, 2 skipped
```

跳过项是 opt-in 的真实 provider 契约测试（`tests/integration/test_provider_contract.py`，
设置 `VELA_LIVE_CONTRACT=1` 与 `DASHSCOPE_API_KEY` 后才运行，见第 8 节）；
符号链接逃逸用例在允许创建符号链接的环境执行。

---

## 7. 子代理 / MCP / 常驻服务 / TUI 的验证方式

这四项不含可比的性能指标（没有"改前/改后"），因此这里记录**验证方式与覆盖点**，
而不是编造数字。用例数取自 `python -m pytest <file> -q`。

| 模块 | 用例 | 验证内容 |
| --- | --- | --- |
| 子代理 `test_subagent.py` | 5 | 子代理独立会话与上下文；父代理拿到摘要；子代理超步数失败以工具错误返回；`max_depth=0` 时不暴露工具；白名单生效；子会话 `one_shot` 且关闭 |
| MCP 协议 `test_mcp_protocol.py` | 7 | 单行 framing 往返；非法 JSON/缺 envelope 报错；content 渲染（文本/图片/资源/未知）；工具名规范化与 64 字符截断 |
| MCP 客户端 `test_mcp_client.py` | 7 | 握手与 `tools/list`；`tools/call` 文本结果；`isError` 透传；未知工具错误码；超时；重复 `close` 幂等；二进制缺失时给出可读错误 |
| MCP 服务端 `test_mcp_server.py` | 7 | `initialize`/`tools/list` 形状；默认只暴露只读工具；按策略放行与拒绝；未知工具/未知方法错误码；通知不产生响应；**通过 CLI 子进程端到端**（`vela mcp serve` + 客户端） |
| MCP 运行时 `test_mcp_runtime.py` | 3 | 循环内调用 `mcp__demo__echo`；服务器不可用时工具集降级而 run 继续；`strict=true` 时中止 |
| daemon 协议 `test_daemon_protocol.py` | 5 | 帧编解码；state 文件往返；版本校验；缺失 state 的提示 |
| daemon `test_daemon.py` | 8 | 令牌校验；ping；流式 token 帧拼接等于最终文本；关闭流式后无事件；会话列表/历史；同会话并发 run 串行化；stop；**真实 CLI 子进程端到端** |
| TUI `test_tui.py` | 4 | 提交后渲染答案；Enter 提交路径；审批弹窗拒绝后模型收到 tool error；允许一次后继续执行 |

共同点：四项都复用 `AgentRunner` / `ToolExecutor` 的真实路径，只有 provider 换成
`mock`，因此不依赖网络与密钥，也验证了"新增前端不改变治理路径"这条不变量
（daemon 端到端与 MCP 服务端测试都覆盖到权限与 Hook 生效）。

---

## 8. 真实 provider 契约验证：阿里云百炼（DashScope）`qwen-plus`

前 7 节的测试与基准都跑在 `mock` provider 上，用来隔离运行时自身的逻辑；
本节是唯一对真实服务发起请求的证据，由 `scripts/verify_provider_contract.py` 生成，
原始数据见 `benchmarks/results/provider_contract.json`。

生成环境：Windows 11 (win32)，Python 3.13.16；内置 `dashscope` provider
（OpenAI 兼容模式，`https://dashscope.aliyuncs.com/compatible-mode/v1`），
模型 `qwen-plus`（目录窗口 131 072）。**结果：13 / 13 通过。**

| 检查项 | 结果 |
| --- | --- |
| 非流式文本 | 返回 `PONG-VELA`，单次 960.7 ms |
| 流式文本 vs 非流式 | 3 个 chunk 拼装一致；首 token 292.4 ms，总耗时 397.4 ms |
| usage 上报（流式与非流式） | 两者均为 in=22 / out=5 |
| 非流式 tool_call | `read_file {"path": "notes.txt"}`，`stop_reason=tool_use` |
| 流式 tool_calls 拼装 | 同上（id 非空、参数 JSON 可解析），`stop_reason=tool_use` |
| 输入 token 估计 vs 官方 usage（带 2 个 tool schema） | 估计 300 / 实际 390，**误差 23.1%** |
| 端到端 `AgentRunner` | `success`，2 步、2 次真实工具调用（`write_file` → `read_file`），2517 ms |
| 端到端 token / 成本 | in=3073 / out=60，`cost_usd=$0.0013012`（0.4 / 1.2 USD/Mtok，与公式重算一致） |
| 端到端 trace / 会话 | 25 条事件（含 2 条 `llm.usage`、2 条 `tool.finished`）；`thread.jsonl` 落盘 |
| 错误凭证 | HTTP 401，`retryable=false`，189.7 ms 返回（未触发重试） |

说明与边界：

- 契约测试 `tests/integration/test_provider_contract.py` 为 opt-in（`VELA_LIVE_CONTRACT=1` +
  `DASHSCOPE_API_KEY`），默认测试套件保持离线确定；CI 的 `live-contract` job 在配置了
  `DASHSCOPE_API_KEY` secret 时执行。
- token 估计使用 `cl100k_base`，不是 Qwen 官方分词器；23.1% 的偏差说明它只适合请求前的
  预算预检，上下文占用必须采用 provider 返回的 usage（`llm.usage` 事件取后者）。
- 价格取目录内的 USD 快照（0.4 / 1.2 USD/Mtok），仅用于成本报告，不用于对账；缓存命中的
  token 按全价计（偏保守）。
- 「首个 token 之前才重试、已输出后不重试」由 `tests/unit/test_http_retry.py` 以故障注入
  覆盖（429 重试、503 重试至上限、流中断后不重试、401 立即失败）；真实 429/超时未在本节复现。
- 仅覆盖 `qwen-plus` 与北京地域端点，不代表其他模型或地域。

---

## 局限

1. 并发基准用 `mock` provider 与模拟 I/O，测的是**调度与执行开销**，不含真实网络抖动；
   真实工具的耗时分布更偏长尾，批内并发受最慢调用约束。
2. 依赖分析依赖工具声明的 `ToolAccess`。声明错误的工具会被并行执行（因此内置 `shell`
   一律声明为 opaque，宁可不并发也不猜）。
3. 权限判定是**静态启发式**：`python -c "..."` 这类图灵完备载荷无法穷举，只能落到 `ask`。
   真正的隔离应叠加容器/用户权限，而不是只依赖本层。
4. tokenizer 精度以 `cl100k_base` 为真值；对 Anthropic 模型这是代理值，不是官方分词器。
5. MCP 走 stdio，每次工具调用的延迟等于一次进程内 RPC；服务器进程崩溃会失败掉待处理请求，
   但不会自动重启（`mcp.strict` 只决定是否让整个 run 失败）。
6. daemon 的鉴权是"本机单用户"模型（loopback + 文件权限 + token），不是多租户方案；
   跨用户隔离需要额外的身份层。
7. 真实 provider 只验证了阿里云百炼 `qwen-plus` 一条链路（13 项）；Anthropic、OpenAI 及
   其他兼容网关共用同一套接口，但未逐一实测。token 估计与 Qwen 官方 usage 的 23.1% 偏差
   见第 8 节。




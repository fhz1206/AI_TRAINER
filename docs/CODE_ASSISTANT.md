# 代码助手（OpenAI 兼容接口）配置与使用说明

> 相关代码：`ai_assistant.py`、`blueprints/assistant.py`、`blueprints/admin.py`、
> `static/js/assistant-widget.js`、`templates/admin.html`

训练页和测试页都内置了「🤖 AI 助手」，调用管理员配置的 **OpenAI 兼容 Chat Completions** 大模型：

- **测试页**：解释测试代码、按报错修复、补全、优化、自由提问；可一键「应用到编辑器」
- **训练页**：根据任务描述给出训练参数建议（d_model / n_layers / learning_rate / epochs / batch_size 等）
- **回复面板**：显示 TTFT（首 token 延迟）、总耗时、输入/输出 tokens、输出速度、上下文长度、最大输出、
  Agent 步骤；管理员可在「📊 Token 消耗」面板查看累计消耗与每次请求明细

---

## 1. 默认配置：全部留空

**平台不内置任何服务商、模型或 API Key。** 默认值为：

| 配置项 | 默认值 |
|--------|--------|
| 启用（enabled） | ❌ 关 |
| API 地址（base_url） | 空 |
| 模型名（model） | 空 |
| API Key（api_key） | 空 |
| 系统提示词（system_prompt） | 空（只用内置提示词） |
| Agent 模式（agent_mode） | ❌ 关 |
| 多模态（multimodal） | ❌ 关 |
| 上下文长度（context_length） | `32768` tokens（面板显示 32K） |
| 最大输出（max_tokens） | `2048` tokens（面板显示 2K） |
| 请求超时（timeout） | `120` 秒 |

未配置（或关闭、缺地址/模型/Key）时，训练页/测试页的 AI 按钮显示「🤖 AI 助手（未启用）」并禁用，
**不影响训练、测试等其它功能**。管理员在「管理面板 → 🤖 代码助手」填好配置并勾选「启用代码助手」后即可使用。

---

## 2. 管理员配置（管理面板 → 🤖 代码助手）

1. 管理员登录 → 访问 `/admin` → 点 **🤖 代码助手**
2. 填写 **API 地址**（任意 OpenAI 兼容端点，写到 `/v1`，例如自建 vLLM / SGLang / Ollama / 各家兼容网关）
3. 填写 **模型名**（大小写敏感）与 **API Key**（本地/内网地址允许留空）
4. 按需调整：**上下文长度**（K / M 下拉）、**最大输出**（K tokens）、**请求超时**、
   **Agent 模式**、**支持多模态**、**自定义系统提示词**
5. 勾选 **启用代码助手** → 点 **💾 保存** → 点 **🔌 测试连通性**（会发一条极短流式请求并回报 TTFT 与输出 tokens）
6. 想停用：取消勾选「启用代码助手」并保存

### 配置项说明

| 配置项 | 说明 |
|--------|------|
| 启用代码助手 | 总开关。关闭后所有用户立即无法调用（`/api/assistant/chat` 返回 400） |
| API 地址 | 任意 OpenAI 兼容的 `/v1` 端点；末尾带不带 `/chat/completions` 都兼容 |
| 模型名 | Model ID（大小写敏感） |
| API Key | 只保存在服务端 `instance/assistant_config.json`，面板回显为脱敏形式；输入框留空 = 不修改；「🗑 清除 Key」可清空 |
| 请求超时 | 单次上游请求超时（秒），5 ~ 600 |
| 上下文长度 | 输入上下文上限，面板用「数字 + K/M」填写（如 `32 K`、`64 K`、`1 M`）；后端会按它裁剪输入（见 §3.3） |
| 最大输出 | 单次生成的最大 tokens，面板按 **K tokens** 填写（如 `2` = 2048）；范围 64 ~ 128K，且不超过上下文长度的一半 |
| 自定义系统提示词 | 可选，**追加**在内置系统提示词之后；留空 = 只用内置提示词 |
| Agent 模式 | 开启后允许模型调用 `check_python_syntax` 工具做多步校验（最多 3 步），见 §3.4 |
| 支持多模态 | 开启后测试页出现「🖼 附图」按钮，可随提问发送图片（模型需支持 vision / image_url），见 §3.5 |

> **强制流式**：所有调用都固定 `stream=true`（无开关，不可关闭）；后端解析上游 SSE 并转发给前端，
> 因此前端回复是逐字出现的。

### 配置文件与环境变量

- 面板保存位置：`<项目根>/instance/assistant_config.json`（JSON，含明文 `api_key`，已在 `.gitignore` 中忽略，**不要提交**）
- 环境变量只作为「面板保存前的初始值」，面板保存后即覆盖：

| 环境变量 | 说明 | 默认 |
|----------|------|------|
| `AI_ENABLED` | 是否启用（`1/true/yes/on`） | `0` |
| `AI_API_BASE` | OpenAI 兼容地址 | 空 |
| `AI_API_KEY` | API Key | 空 |
| `AI_API_MODEL` | 模型名 | 空 |
| `AI_SYSTEM_PROMPT` | 自定义系统提示词 | 空 |
| `AI_AGENT_MODE` | Agent 模式 | `0` |
| `AI_MULTIMODAL` | 多模态 | `0` |
| `AI_CONTEXT_LENGTH` | 上下文长度（tokens） | `32768` |
| `AI_MAX_TOKENS` | 最大输出（tokens） | `2048` |
| `AI_TIMEOUT` | 超时（秒） | `120` |

---

## 3. 行为说明

### 3.1 强制流式与 TTFT

- 上游请求体固定携带 `stream: true` 与 `stream_options: {"include_usage": true}`
  （若上游因不支持 `stream_options` 返回 400，会自动去掉该字段重试一次）。
- 后端逐行解析上游 `data: {...}` SSE，把增量文本作为 `delta` 事件转发；前端用 `fetch` + `ReadableStream` 实时渲染。
- **TTFT** = 从发起上游请求到收到第一个正文 token 的时间（毫秒）。
- **总耗时** = 从请求开始到流结束。
- **输出速度** = 输出 tokens ÷ （总耗时 − TTFT）。
- **tokens 数**优先取上游 `usage`（`prompt_tokens / completion_tokens / total_tokens`），
  上游未返回时按字符估算（CJK 约 1 token/字，ASCII 约 4 字符/token）。

### 3.2 回复面板上的指标

每次回复下方会显示一行：

```
⚡ TTFT 620 ms · 总耗时 2.41 s · 输入 123 tok · 输出 45 tok · 42.1 tok/s · 上下文 32K · 最大输出 2K
```

若开启 Agent 模式 / 附了图片 / 输入被截断，会追加 `· Agent 2 步`、`· 多模态`、`· ⚠ 已按上下文截断`。

### 3.3 上下文长度与自动裁剪

- 上下文预算 = `context_length − max_tokens`（给输出留余量）。
- 输入超出预算时，后端从最后一条用户消息末尾按比例截断，并追加 `…（已按上下文长度截断）`，
  同时统计标记 `truncated=true`（前端显示「⚠ 已按上下文截断」）。
- 输入单次上限：代码 60000 字符、错误信息 4000、提问 4000（超出部分截掉后再按上下文裁剪）。

### 3.4 Agent 模式

开启后，系统提示词会追加工具说明；模型可以通过输出**一行 JSON** 来调用工具：

```json
{"tool": "check_python_syntax", "code": "x = 1\nprint(x)"}
```

- 可用工具：`check_python_syntax`（用 `ast.parse` 校验 Python 语法，纯内存、不读文件、不联网）
- 流程：后端解析工具调用 → 执行 → 把结果作为 `【工具结果】…` 回传 → 模型继续，最多 **3 步**
- 前端在指标区逐条显示 `🔧 Agent 第 N 步：check_python_syntax → 通过/失败（摘要）`
- 模型不需要工具时直接正常回答即可；Agent 模式下每轮仍是流式请求（为便于识别工具调用，仅最终轮向界面输出文本）

### 3.5 多模态（图片输入）

- 管理员勾选「支持多模态」后，**测试页** AI 工具栏出现「🖼 附图」按钮，最多附带 **2 张图片**；
- 前端用 canvas 将图片缩放到最长边 1280px 并转 JPEG（透明底垫白），单张原图 ≤ 8MB、data URL ≤ 6MB；
- 后端把用户消息内容组装为 OpenAI 多模态格式：
  `[{"type":"text","text":...},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}]`
- 未开启多模态时，请求里附带的图片会被忽略；
- 注意：只有视觉模型（如 *-VL / vision 系列）才能理解图片，文本模型请勿开启。

### 3.6 系统提示词

- 内置系统提示词按页面/框架生成（测试页写明注入变量与指标格式，训练页写明可训练模型与参数名）；
- 管理员保存的「自定义系统提示词」会以 `【管理员自定义系统提示词】` 段落**追加**在内置提示词之后，不会覆盖内置约定。

---

## 4. Token 消耗面板（管理面板 → 📊 Token 消耗）

管理面板新增独立标签页「📊 Token 消耗」，数据持久化在 `instance/assistant_usage.json`：

- **顶部 6 个统计卡片**：累计请求数、累计 Tokens、输入 Tokens、输出 Tokens、平均 TTFT (ms)、平均速度 (tok/s)
- **最近请求明细（最多保留 200 条，默认展示最近 50 条）**：
  时间、用户 ID、页面/动作、模型、Tokens（入/出/合）、TTFT、耗时、速度、特性（Agent 步数 / 多模态 / 已截断）、成功/失败
- **底部汇总**：累计成功/失败次数、平均耗时、Agent 请求数、多模态请求数、截断次数
- 按钮：**🔄 刷新**、**🗑 清空统计**（不可恢复，需确认）
- 失败请求也会记录（tokens 为 0，状态显示 ❌ 并可在悬浮提示里看到错误摘要）

---

## 5. 接口

### 5.1 用户端（需登录）

`GET /api/assistant/status`

```json
{"status":"success","configured":true,"enabled":true,"model":"my-model",
 "base":"https://endpoint.example/v1","has_api_key":true,"stream":true,
 "agent_mode":false,"multimodal":false,"context_length":32768,"max_tokens":2048,
 "has_system_prompt":false,"mode":"openai-compatible-stream"}
```

`POST /api/assistant/chat`

```json
{
  "action": "explain | fix | complete | optimize | suggest_params | custom",
  "page": "test | train",
  "framework": "image | text_generation | ...",
  "code": "当前编辑器中的代码 / 训练任务描述",
  "question": "action=custom 时的提问",
  "error": "上一次运行测试的错误输出（fix 时可选）",
  "images": ["data:image/jpeg;base64,..."]
}
```

- 未启用/未配置、参数缺失时返回普通 JSON 错误（HTTP 400）。
- 正常时返回 `Content-Type: text/event-stream`，每帧 `data: <JSON>\n\n`，事件类型：

| 事件 | 示例 | 说明 |
|------|------|------|
| `meta` | `{"type":"meta","model":"…","context_length":32768,"max_tokens":2048,"agent_mode":false,"multimodal":false}` | 开始 |
| `agent` | `{"type":"agent","step":1,"tool":"check_python_syntax","ok":true,"summary":"…"}` | Agent 工具步骤 |
| `delta` | `{"type":"delta","text":"增量文本"}` | 增量内容 |
| `done` | `{"type":"done","answer":"完整回答","stats":{…},"agent_trace":[…]}` | 结束（含统计） |
| `error` | `{"type":"error","message":"…","stats":{…}}` | 失败（流内） |

`stats` 字段：`model / ttft_ms / duration_ms / prompt_tokens / completion_tokens / total_tokens /
tokens_per_second / context_length / max_tokens / stream / agent_mode / agent_steps / multimodal / truncated`。

### 5.2 管理员端（需管理员）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/admin/api/assistant` | 读取配置（Key 脱敏） |
| POST | `/admin/api/assistant/config` | 修改配置：`enabled` / `base_url` / `model` / `api_key` / `system_prompt` / `agent_mode` / `multimodal` / `context_length` / `max_tokens` / `timeout` |
| POST | `/admin/api/assistant/test` | 连通性测试（流式，返回 TTFT 与输出 tokens） |
| GET | `/admin/api/assistant/usage?limit=50` | Token 消耗汇总 + 最近明细 |
| POST | `/admin/api/assistant/usage/reset` | 清空 Token 消耗统计 |

---

## 6. 内置提示词约定（摘要）

系统提示词里写明了本平台注入给测试代码的变量：

- `model_path`（模型文件路径 / 内置手部检测模型）
- `test_data_path`（已上传测试数据路径）
- `framework`（当前测试框架）
- 已注入模块：`torch / cv2 / np / plt / os / sys / json / pandas / mp`
- 指标输出格式（供后端正则提取）：`准确率: 95.60%`、`Loss: 0.123`、`困惑度（PPL）: 3.21`

训练页提示词会列出可训练模型与关键参数名（image_cnn / image_vit / 扩散 / text_generation /
text_classifier / multimodal_stream 与 attention_type 可选值），让模型给出对症的参数建议。
最终回答会自动去掉 ```python 围栏，便于一键应用到编辑器。

---

## 7. 安全说明

- 用户接口要求登录；不会执行模型返回的代码（只有用户点「✅ 应用到编辑器」并自行「运行测试」才会执行）。
- `api_key` 只从服务端配置/环境变量读取，接口响应、日志、前端都不会出现明文。
- 管理接口（配置 / 连通性 / Token 消耗）均需管理员权限，普通用户访问返回 403。
- Agent 工具只做纯内存的 `ast.parse` 语法校验，不接触文件系统与网络。
- 单次请求有长度上限，且再经上下文长度裁剪兜底。

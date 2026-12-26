"""ai_assistant.py — 代码助手（OpenAI 兼容 Chat Completions，强制流式）

功能：
  - 训练页 / 测试页的 AI 助手共用本模块；管理员在「管理面板 → 🤖 代码助手」配置
  - 默认配置全部留空（不内置任何服务商 / 模型 / Key），未配置时助手自动禁用
  - 强制流式（stream=True）：后端解析上游 SSE，向前端转发增量
  - 支持自定义系统提示词（追加在内置提示词之后）
  - 支持 Agent 模式：模型可调用 `check_python_syntax` 工具做多步校验
  - 支持多模态：模型支持图片输入时，可把用户附带的图片作为 image_url 发送
  - 支持上下文长度（tokens，管理员用 K/M 填写）与最大输出（tokens，管理员用 K 填写）
  - 统计 TTFT / 总耗时 / tokens 数 / 输出速度，并记录 token 消耗供管理面板展示

配置优先级（从高到低）：
  1. 管理员面板保存的：<项目根>/instance/assistant_config.json
  2. 环境变量：AI_ENABLED / AI_API_BASE / AI_API_KEY / AI_API_MODEL / AI_SYSTEM_PROMPT /
               AI_AGENT_MODE / AI_MULTIMODAL / AI_CONTEXT_LENGTH / AI_MAX_TOKENS / AI_TIMEOUT
  3. 内置默认值：全部留空、enabled=False

仅使用标准库（urllib），不引入新的第三方依赖。
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

from config import Config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, 'instance')
CONFIG_PATH = os.path.join(INSTANCE_DIR, 'assistant_config.json')
USAGE_PATH = os.path.join(INSTANCE_DIR, 'assistant_usage.json')

# 默认全部留空：平台不内置任何服务商 / 模型 / Key
DEFAULT_BASE = ''
DEFAULT_MODEL = ''
DEFAULT_ENABLED = False

# 取值范围
_MAX_TOKENS_MIN, _MAX_TOKENS_MAX = 64, 131072       # 最大输出：64 ~ 128K tokens
_CONTEXT_MIN, _CONTEXT_MAX = 1024, 4 * 1024 * 1024  # 上下文：1K ~ 4M tokens
_SYSTEM_PROMPT_MAX = 8000
_TIMEOUT_MIN, _TIMEOUT_MAX = 5.0, 600.0
_AGENT_MAX_STEPS = 3
_MAX_RECORDS = 200

_CFG_KEYS = ('enabled', 'base_url', 'model', 'api_key', 'system_prompt',
             'agent_mode', 'multimodal', 'context_length', 'max_tokens', 'timeout')


def _to_bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    s = str(v).strip().lower()
    if s in ('1', 'true', 'yes', 'on'):
        return True
    if s in ('0', 'false', 'no', 'off', ''):
        return False
    return default


def _to_int(v, default, lo, hi):
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


# ==================== 配置读写 ====================

def _env_defaults():
    """从环境变量（Config）读取默认值；未设置时全部留空 / 关闭。"""
    return {
        'enabled': _to_bool(getattr(Config, 'AI_ENABLED', DEFAULT_ENABLED), DEFAULT_ENABLED),
        'base_url': (getattr(Config, 'AI_API_BASE', '') or '').strip(),
        'model': (getattr(Config, 'AI_API_MODEL', '') or '').strip(),
        'api_key': (getattr(Config, 'AI_API_KEY', '') or '').strip(),
        'system_prompt': str(getattr(Config, 'AI_SYSTEM_PROMPT', '') or ''),
        'agent_mode': _to_bool(getattr(Config, 'AI_AGENT_MODE', False), False),
        'multimodal': _to_bool(getattr(Config, 'AI_MULTIMODAL', False), False),
        'context_length': _to_int(getattr(Config, 'AI_CONTEXT_LENGTH', 32768),
                                  32768, _CONTEXT_MIN, _CONTEXT_MAX),
        'max_tokens': _to_int(getattr(Config, 'AI_MAX_TOKENS', 2048),
                              2048, _MAX_TOKENS_MIN, _MAX_TOKENS_MAX),
        'timeout': float(getattr(Config, 'AI_TIMEOUT', 120) or 120),
    }


def _load_file():
    try:
        with open(CONFIG_PATH, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _cast(key, value):
    if key in ('enabled', 'agent_mode', 'multimodal'):
        return _to_bool(value, False)
    if key == 'context_length':
        return _to_int(value, 32768, _CONTEXT_MIN, _CONTEXT_MAX)
    if key == 'max_tokens':
        return _to_int(value, 2048, _MAX_TOKENS_MIN, _MAX_TOKENS_MAX)
    if key == 'timeout':
        try:
            return max(_TIMEOUT_MIN, min(_TIMEOUT_MAX, float(value)))
        except (TypeError, ValueError):
            return 120.0
    if key == 'system_prompt':
        return str(value or '')[:_SYSTEM_PROMPT_MAX]
    return str(value or '').strip()


def get_config(mask_key=True):
    """读取生效配置（环境变量默认 + 面板保存覆盖）。mask_key=True 时 api_key 脱敏。"""
    cfg = _env_defaults()
    saved = _load_file()
    for k in _CFG_KEYS:
        if k in saved:
            cfg[k] = _cast(k, saved[k])
    # 管理员在面板里「保存」过之后，saved 里有全量键（含空字符串），因此会覆盖环境变量。
    if mask_key:
        raw_key = cfg.get('api_key', '')
        cfg['has_api_key'] = bool(raw_key)
        cfg['api_key'] = _mask(raw_key)
    return cfg


def _mask(key):
    """脱敏显示：只保留前 3 后 4 位"""
    if not key:
        return ''
    if len(key) <= 8:
        return '*' * len(key)
    return f'{key[:3]}…{key[-4:]}'


def _raw_config():
    """内部用：带明文 api_key 的配置"""
    return get_config(mask_key=False)


def _write_file(payload):
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    tmp = CONFIG_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG_PATH)


def set_config(enabled=None, base_url=None, model=None, api_key=None,
               system_prompt=None, agent_mode=None, multimodal=None,
               context_length=None, max_tokens=None, timeout=None):
    """管理员更新配置并持久化到 instance/assistant_config.json，返回脱敏后的当前配置。

    - api_key 传空字符串 '' 表示清空；传 None 表示不改
    - base_url / model 传空字符串表示清空（恢复为「未配置」）
    """
    merged = {k: _raw_config()[k] for k in _CFG_KEYS}
    if enabled is not None:
        merged['enabled'] = _to_bool(enabled, merged['enabled'])
    if base_url is not None:
        merged['base_url'] = str(base_url).strip()
    if model is not None:
        merged['model'] = str(model).strip()
    if api_key is not None:
        merged['api_key'] = str(api_key).strip()
    if system_prompt is not None:
        merged['system_prompt'] = str(system_prompt)[:_SYSTEM_PROMPT_MAX]
    if agent_mode is not None:
        merged['agent_mode'] = _to_bool(agent_mode, merged['agent_mode'])
    if multimodal is not None:
        merged['multimodal'] = _to_bool(multimodal, merged['multimodal'])
    if context_length is not None:
        merged['context_length'] = _to_int(context_length, merged['context_length'],
                                           _CONTEXT_MIN, _CONTEXT_MAX)
    if max_tokens is not None:
        merged['max_tokens'] = _to_int(max_tokens, merged['max_tokens'],
                                       _MAX_TOKENS_MIN, _MAX_TOKENS_MAX)
    if timeout is not None:
        try:
            merged['timeout'] = max(_TIMEOUT_MIN, min(_TIMEOUT_MAX, float(timeout)))
        except (TypeError, ValueError):
            pass
    # 上下文长度必须大于最大输出，否则自动收敛最大输出
    if merged['max_tokens'] > merged['context_length'] // 2:
        merged['max_tokens'] = max(_MAX_TOKENS_MIN, merged['context_length'] // 2)
    _write_file({k: merged[k] for k in _CFG_KEYS})
    return get_config(mask_key=True)


def is_enabled():
    """是否可用：开关打开 且 配好了 base_url / model，且（有 Key 或指向本地/内网）。"""
    cfg = _raw_config()
    if not cfg.get('enabled'):
        return False
    if not (cfg.get('base_url') or '').strip() or not (cfg.get('model') or '').strip():
        return False
    base = (cfg.get('base_url') or '').lower()
    local = ('localhost' in base) or ('127.0.0.1' in base) or ('192.168.' in base)
    if not cfg.get('api_key') and not local:
        return False
    return True


def is_configured():
    """兼容旧调用：等价于 is_enabled()"""
    return is_enabled()


def public_info():
    """给前端展示的配置摘要（绝不包含 API Key 明文）"""
    cfg = get_config(mask_key=True)
    enabled = is_enabled()
    return {
        'configured': enabled,
        'enabled': bool(cfg.get('enabled')),
        'model': cfg.get('model', '') if enabled else '',
        'base': cfg.get('base_url', '') if enabled else '',
        'has_api_key': cfg.get('has_api_key', False),
        'stream': True,
        'agent_mode': bool(cfg.get('agent_mode')),
        'multimodal': bool(cfg.get('multimodal')),
        'context_length': int(cfg.get('context_length') or 0),
        'max_tokens': int(cfg.get('max_tokens') or 0),
        'has_system_prompt': bool((cfg.get('system_prompt') or '').strip()),
    }


def status_detail():
    """管理员面板用：含脱敏 key、全部配置与可用性判断"""
    cfg = get_config(mask_key=True)
    cfg['configured'] = is_enabled()
    cfg['has_system_prompt'] = bool((cfg.get('system_prompt') or '').strip())
    return cfg


# ==================== Token 估算 & 上下文裁剪 ====================

def estimate_tokens(text):
    """粗略估算文本 tokens：CJK 等非 ASCII 字符约 1 token/字，ASCII 约 4 字符/token。"""
    if not text:
        return 0
    s = str(text)
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    ascii_n = len(s) - non_ascii
    return int(non_ascii + ascii_n / 4 + 0.999)


def _message_tokens(msg):
    content = msg.get('content')
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict):
                if part.get('type') == 'text':
                    total += estimate_tokens(part.get('text', ''))
                elif part.get('type') == 'image_url':
                    total += 256  # 图片按约 256 tokens 估算
        return total + 4
    return estimate_tokens(content or '') + 4


def _fit_messages(messages, budget):
    """在预算内裁剪消息文本（从最后一条用户消息末尾截断），返回 (messages, truncated)。"""
    total = sum(_message_tokens(m) for m in messages)
    if total <= budget:
        return messages, False
    budget = max(256, int(budget))
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get('content'), list):
            m['content'] = [dict(p) if isinstance(p, dict) else p for p in m['content']]
        out.append(m)

    truncated = False
    for _ in range(64):
        if total <= budget:
            break
        # 找到最近一条仍有可裁剪文本的 user 消息
        target = None
        for m in reversed(out):
            if m.get('role') != 'user':
                continue
            c = m.get('content')
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get('type') == 'text' and part.get('text'):
                        target = (part, 'text')
                        break
            elif isinstance(c, str) and c:
                target = (m, 'content')
            if target:
                break
        if not target:
            break
        holder, field = target
        text = holder[field]
        cur_tokens = estimate_tokens(text)
        if cur_tokens <= 32:
            # 太短无法再裁，直接清空避免死循环
            holder[field] = '…（已按上下文长度截断）'
        else:
            keep_tokens = max(24, min(cur_tokens - 1, budget - (total - cur_tokens) - 16))
            ratio = keep_tokens / max(cur_tokens, 1)
            keep = max(16, min(len(text) - 1, int(len(text) * ratio)))
            holder[field] = text[:keep] + '\n…（已按上下文长度截断）'
        truncated = True
        total = sum(_message_tokens(m) for m in out)
    return out, truncated


# ==================== 系统提示词 ====================

def _base_system_prompt(framework, page='test'):
    framework = (framework or 'image').lower()
    if page == 'train':
        return f"""你是「统一训练平台」训练页的 AI 助手。

当前训练分区：{framework}

平台可训练模型与关键参数：
- 图像分类 CNN（image_cnn）：image_size, num_classes, base_channels, learning_rate, epochs, batch_size
- 图像分类 ViT（image_vit）：image_size, patch_size, num_classes, d_model, n_layers, n_heads, d_ff, attention_type
- 扩散生成/编辑（image_diffusion / image_edit_diffusion）：image_size(建议32/64), base_channels, num_timesteps
- 文本生成（text_generation）：vocab_size, max_seq_len, d_model, n_layers, n_heads, d_ff, dropout, attention_type, use_moe, use_mla
- 语言分类（text_classifier）：vocab_size, max_seq_len, d_model, n_layers, n_heads, d_ff, attention_type
- 多模态（multimodal_stream）：vocab_size, image_size, patch_size, d_model, n_layers, n_heads, d_ff, max_seq_len, attention_type
- attention_type 可选：full / flash / linear

请用中文回答，给出具体可用的参数建议（数值），必要时给出训练建议（epochs/lr/batch_size 的取舍）。
不要编造平台没有的功能。"""

    return f"""你是「统一训练平台」模型测试页的 Python 代码助手。

当前测试框架：{framework}

平台运行测试代码时的约定（代码会在服务端执行，变量已为你注入，直接使用即可）：
- model_path: 训练好的模型文件路径（.safetensors），或 "内置手部检测模型"
- test_data_path: 已上传的测试数据路径（zip 解压后的目录 / 图片路径），可能为空
- framework: 当前测试框架字符串
- 已注入的模块：torch, cv2, np, plt, os, sys, json, pandas, mp
- 加载模型请使用平台提供的 model_io.load_model(model_path)
- 需要打印指标时使用格式：
    准确率: 95.60%    （正则匹配 `准确率[：:]\s*([\d.]+)%`）
    Loss: 0.123       （正则匹配 `Loss[：:]\s*([\d.]+)`）
    困惑度（PPL）: 3.21 （正则匹配 `困惑度（PPL）[：:]\s*([\d.]+|inf)`）
- 不要修改/删除服务器上的文件，只做读取与推理；不要访问网络。

请只输出代码，不要输出 Markdown 代码块围栏（```python ... ```），
用简短中文注释解释关键步骤；如用户要求解释/排错，则用中文直接回答。"""


_AGENT_PROMPT = f"""【Agent 模式已开启】
你可以调用工具来验证你的结论（最多 {_AGENT_MAX_STEPS} 步）：
1. `check_python_syntax` —— 校验一段 Python 代码的语法是否正确，参数：code（要检查的完整代码字符串）。

需要调用工具时，请**只输出一行 JSON**（不要输出其它文字，也不要加代码块围栏）：
{{"tool": "check_python_syntax", "code": "要检查的 Python 代码"}}
收到【工具结果】后，再决定是继续调用工具还是输出最终回答。
不需要工具时直接输出最终回答。"""


def _system_prompt(framework, page='test'):
    """兼容旧调用：内置系统提示词"""
    return _base_system_prompt(framework, page)


def build_system_prompt(framework, page, cfg=None):
    """内置系统提示词 + 管理员自定义系统提示词 +（可选）Agent 模式说明"""
    cfg = cfg or {}
    parts = [_base_system_prompt(framework, page)]
    extra = (cfg.get('system_prompt') or '').strip()
    if extra:
        parts.append('【管理员自定义系统提示词】\n' + extra)
    if cfg.get('agent_mode'):
        parts.append(_AGENT_PROMPT)
    return '\n\n'.join(parts)


# ==================== Agent 工具 ====================

def _parse_tool_call(text):
    """从模型输出里解析 {"tool": ..., ...}；不是工具调用返回 None。"""
    t = (text or '').strip()
    if not t:
        return None
    # 去掉 ```json 围栏
    if t.startswith('```'):
        lines = t.split('\n')
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith('```'):
            lines = lines[:-1]
        t = '\n'.join(lines).strip()
    candidates = [t]
    first, last = t.find('{'), t.rfind('}')
    if first != -1 and last > first:
        candidates.append(t[first:last + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get('tool'):
            return obj
    return None


def _run_tool(call):
    """执行工具，返回 (ok, summary)。只有纯内存操作，不触碰文件系统/网络。"""
    name = str(call.get('tool') or '').strip()
    if name == 'check_python_syntax':
        code = call.get('code')
        if not isinstance(code, str) or not code.strip():
            return False, '缺少 code 参数'
        import ast
        try:
            ast.parse(code)
            return True, '语法检查通过（ast.parse 成功）'
        except SyntaxError as e:
            return False, f'语法错误：第 {e.lineno} 行 {e.msg}'
        except Exception as e:  # noqa: BLE001
            return False, f'校验失败：{e}'
    return False, f'未知工具：{name}（可用：check_python_syntax）'


# ==================== 上游调用（强制流式） ====================

class UpstreamError(Exception):
    pass


def _chat_url(base):
    base = (base or '').rstrip('/')
    return base if base.endswith('/chat/completions') else base + '/chat/completions'


def _headers(cfg):
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream',
        'User-Agent': 'AI_TRAINER-code-assistant/1.3',
    }
    if cfg.get('api_key'):
        headers['Authorization'] = f'Bearer {cfg["api_key"]}'
    return headers


def _open_upstream(url, headers, payload, timeout):
    def _do(p):
        data = json.dumps(p, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers=headers, method='POST')
        return urllib.request.urlopen(req, timeout=timeout)

    try:
        return _do(payload)
    except urllib.error.HTTPError as e:
        detail = ''
        try:
            detail = e.read().decode('utf-8', errors='replace')[:600]
        except Exception:
            pass
        # 部分兼容层不认识 stream_options：400 时去掉后自动重试一次
        if e.code == 400 and 'stream_options' in payload:
            lowered = detail.lower()
            if 'stream_options' in lowered or 'extra' in lowered or 'unknown' in lowered or 'unrecogni' in lowered:
                p2 = dict(payload)
                p2.pop('stream_options', None)
                try:
                    return _do(p2)
                except urllib.error.HTTPError as e2:
                    d2 = ''
                    try:
                        d2 = e2.read().decode('utf-8', errors='replace')[:600]
                    except Exception:
                        pass
                    raise UpstreamError(f'模型服务返回 HTTP {e2.code}：{d2 or e2.reason}')
        raise UpstreamError(f'模型服务返回 HTTP {e.code}：{detail or e.reason}')
    except urllib.error.URLError as e:
        raise UpstreamError(f'无法连接模型服务：{e.reason}')
    except Exception as e:  # noqa: BLE001
        raise UpstreamError(f'调用模型服务失败：{e}')


def _content_text(content):
    if isinstance(content, list):
        return ''.join(p.get('text', '') if isinstance(p, dict) else str(p) for p in content)
    return content or ''


def _stream_once(url, headers, payload, timeout, timing):
    """请求一次上游（强制 stream=True），yield 事件：
       {'kind':'delta','text':...} / {'kind':'usage','usage':{...}}
    """
    resp = _open_upstream(url, headers, payload, timeout)
    with resp:
        ctype = (resp.headers.get('Content-Type') or '').lower()
        if 'text/event-stream' not in ctype:
            # 兼容层忽略 stream 直接返回完整 JSON
            raw = resp.read().decode('utf-8', errors='replace')
            try:
                obj = json.loads(raw)
            except Exception:
                raise UpstreamError(f'模型服务返回了无法解析的内容：{raw[:300]}')
            if isinstance(obj, dict) and obj.get('error'):
                err = obj['error']
                raise UpstreamError('模型服务错误：' + (err.get('message') if isinstance(err, dict) else str(err)))
            if isinstance(obj, dict) and obj.get('usage'):
                yield {'kind': 'usage', 'usage': obj['usage']}
            choices = obj.get('choices') if isinstance(obj, dict) else None
            if not choices:
                raise UpstreamError(f'模型服务返回格式异常：{raw[:300]}')
            msg = choices[0].get('message') or {}
            text = _content_text(msg.get('content')) or (msg.get('reasoning_content') or '')
            if text:
                if timing.get('first_token_ts') is None:
                    timing['first_token_ts'] = time.time()
                yield {'kind': 'delta', 'text': text}
            return

        for raw_line in resp:
            try:
                line = raw_line.decode('utf-8', errors='replace').strip()
            except Exception:
                continue
            if not line or line.startswith(':') or not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data in ('', '[DONE]'):
                if data == '[DONE]':
                    break
                continue
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get('error'):
                err = obj['error']
                msg = err.get('message') if isinstance(err, dict) else str(err)
                raise UpstreamError(f'模型服务错误：{msg}')
            if not isinstance(obj, dict):
                continue
            if obj.get('usage'):
                yield {'kind': 'usage', 'usage': obj['usage']}
            choices = obj.get('choices') or []
            if not choices:
                continue
            delta = choices[0].get('delta') or {}
            if not delta and choices[0].get('message'):
                delta = choices[0]['message']
            text = _content_text(delta.get('content')) or (delta.get('reasoning_content') or '')
            if text:
                if timing.get('first_token_ts') is None:
                    timing['first_token_ts'] = time.time()
                yield {'kind': 'delta', 'text': text}


def _apply_images(messages, images, multimodal):
    """把用户消息里的文本替换为「文本 + image_url」多模态内容数组。"""
    if not images or not multimodal:
        return messages, False
    urls = []
    for u in images[:4]:
        if isinstance(u, str) and u.startswith('data:image/'):
            urls.append(u)
    if not urls:
        return messages, False
    out = []
    for m in messages:
        if m.get('role') == 'user' and isinstance(m.get('content'), str):
            parts = [{'type': 'text', 'text': m['content']}]
            for u in urls:
                parts.append({'type': 'image_url', 'image_url': {'url': u}})
            out.append({'role': 'user', 'content': parts})
        else:
            out.append(m)
    return out, True


def _usage_stats(usage, messages, answer, started, timing, cfg, max_out,
                 context_len, truncated, agent_enabled, agent_steps, multimodal):
    now = time.time()
    duration_ms = int((now - started) * 1000)
    first_ts = timing.get('first_token_ts')
    ttft_ms = int((first_ts - started) * 1000) if first_ts else 0
    usage = usage if isinstance(usage, dict) else {}
    prompt_tokens = usage.get('prompt_tokens')
    completion_tokens = usage.get('completion_tokens')
    total_tokens = usage.get('total_tokens')
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        prompt_tokens = sum(_message_tokens(m) for m in messages)
    if not isinstance(completion_tokens, int) or completion_tokens < 0:
        completion_tokens = estimate_tokens(answer)
    if not isinstance(total_tokens, int) or total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens
    gen_seconds = max(0.001, (now - (first_ts or started)))
    tps = round(completion_tokens / gen_seconds, 1) if completion_tokens else 0.0
    return {
        'model': cfg.get('model', ''),
        'ttft_ms': ttft_ms,
        'duration_ms': duration_ms,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'total_tokens': total_tokens,
        'tokens_per_second': tps,
        'context_length': context_len,
        'max_tokens': max_out,
        'stream': True,
        'agent_mode': bool(agent_enabled),
        'agent_steps': agent_steps,
        'multimodal': bool(multimodal),
        'truncated': bool(truncated),
    }


def stream_chat(messages, framework='image', page='test', temperature=0.2,
                max_tokens=None, images=None, timeout=None):
    """强制流式调用，yield 事件字典：

      {'type': 'meta',  'model', 'context_length', 'max_tokens', 'agent_mode', 'multimodal'}
      {'type': 'agent', 'step', 'tool', 'ok', 'summary'}         Agent 模式下的工具调用
      {'type': 'delta', 'text'}                                   增量文本
      {'type': 'done',  'answer', 'stats', 'agent_trace'}         最终结果
      {'type': 'error', 'message', 'stats'?}                      失败

    messages 为不含 system 的对话（通常一条 user 消息）。
    """
    started = time.time()
    if not is_enabled():
        yield {'type': 'error',
               'message': '代码助手未启用：请联系管理员在「管理面板 → 🤖 代码助手」中启用，'
                          '并填写 API 地址、模型名与 API Key'}
        return

    cfg = _raw_config()
    context_len = int(cfg.get('context_length') or 32768)
    max_out = int(max_tokens or cfg.get('max_tokens') or 2048)
    max_out = max(_MAX_TOKENS_MIN, min(max_out, max(_MAX_TOKENS_MIN, context_len // 2)))
    agent_enabled = bool(cfg.get('agent_mode'))

    system_prompt = build_system_prompt(framework, page, cfg)
    user_messages = list(messages or [])
    user_messages, multimodal_used = _apply_images(user_messages, images, bool(cfg.get('multimodal')))
    full = [{'role': 'system', 'content': system_prompt}] + user_messages

    budget = max(512, context_len - max_out)
    full, truncated = _fit_messages(full, budget)

    yield {'type': 'meta', 'model': cfg.get('model', ''), 'context_length': context_len,
           'max_tokens': max_out, 'agent_mode': agent_enabled, 'multimodal': multimodal_used}

    url = _chat_url(cfg.get('base_url'))
    headers = _headers(cfg)
    req_timeout = float(timeout or cfg.get('timeout') or 120)

    timing = {'first_token_ts': None}
    usage_obj = None
    agent_trace = []
    answer = ''

    base_payload = {
        'model': cfg['model'],
        'temperature': float(temperature),
        'max_tokens': max_out,
        'stream': True,
        'stream_options': {'include_usage': True},
    }

    try:
        if agent_enabled:
            working = list(full)
            for step in range(1, _AGENT_MAX_STEPS + 1):
                payload = dict(base_payload, messages=working)
                round_text = ''
                for ev in _stream_once(url, headers, payload, req_timeout, timing):
                    if ev['kind'] == 'usage':
                        usage_obj = ev['usage']
                    elif ev['kind'] == 'delta':
                        round_text += ev['text']
                if not round_text.strip():
                    raise UpstreamError('模型返回内容为空')
                tool_call = _parse_tool_call(round_text)
                if tool_call and step < _AGENT_MAX_STEPS:
                    ok, summary = _run_tool(tool_call)
                    agent_trace.append({'step': step, 'tool': str(tool_call.get('tool') or ''),
                                         'ok': bool(ok), 'summary': summary})
                    yield {'type': 'agent', 'step': step,
                           'tool': str(tool_call.get('tool') or ''),
                           'ok': bool(ok), 'summary': summary}
                    working.append({'role': 'assistant', 'content': round_text[:4000]})
                    working.append({'role': 'user', 'content':
                                    f'【工具结果】{tool_call.get("tool")}: {summary}\n'
                                    '请基于以上结果继续：如仍需调用工具，按约定的单行 JSON 输出；'
                                    '否则直接输出最终回答（不要再输出 JSON）。'})
                    continue
                answer = round_text
                if answer:
                    yield {'type': 'delta', 'text': answer}
                break
            else:
                answer = answer or round_text
        else:
            payload = dict(base_payload, messages=full)
            chunks = []
            for ev in _stream_once(url, headers, payload, req_timeout, timing):
                if ev['kind'] == 'usage':
                    usage_obj = ev['usage']
                elif ev['kind'] == 'delta':
                    chunks.append(ev['text'])
                    yield {'type': 'delta', 'text': ev['text']}
            answer = ''.join(chunks)
            if not answer.strip():
                raise UpstreamError('模型返回内容为空')
    except UpstreamError as e:
        stats = _usage_stats(None, full, answer, started, timing, cfg, max_out, context_len,
                             truncated, agent_enabled, len(agent_trace), multimodal_used)
        stats['error'] = str(e)
        yield {'type': 'error', 'message': str(e), 'stats': stats}
        return
    except Exception as e:  # noqa: BLE001
        stats = _usage_stats(None, full, answer, started, timing, cfg, max_out, context_len,
                             truncated, agent_enabled, len(agent_trace), multimodal_used)
        stats['error'] = str(e)
        yield {'type': 'error', 'message': f'调用模型服务失败：{e}', 'stats': stats}
        return

    final_answer = _strip_code_fence(answer)
    stats = _usage_stats(usage_obj, full, answer, started, timing, cfg, max_out, context_len,
                         truncated, agent_enabled, len(agent_trace), multimodal_used)
    yield {'type': 'done', 'answer': final_answer, 'stats': stats, 'agent_trace': agent_trace}


def chat(messages, framework='image', page='test', temperature=0.2,
         max_tokens=None, images=None, timeout=None):
    """非流式封装（内部仍强制走流式），返回 (success, text_or_error)。"""
    answer = ''
    stats = None
    trace = []
    for ev in stream_chat(messages, framework=framework, page=page, temperature=temperature,
                          max_tokens=max_tokens, images=images, timeout=timeout):
        if ev['type'] == 'delta':
            answer += ev.get('text', '')
        elif ev['type'] == 'done':
            return True, ev.get('answer', answer)
        elif ev['type'] == 'error':
            return False, ev.get('message', '调用失败')
        elif ev['type'] == 'agent':
            trace.append(ev)
    # 正常不会走到这里
    if answer:
        return True, _strip_code_fence(answer)
    return False, '模型返回内容为空'


def _strip_code_fence(text):
    """去掉模型输出里常见的 ```python ... ``` 围栏，便于直接替换编辑器内容"""
    t = (text or '').strip()
    if t.startswith('```'):
        lines = t.split('\n')
        if lines and lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith('```'):
            lines = lines[:-1]
        return '\n'.join(lines).strip('\n')
    return t


def test_connection():
    """管理员连通性测试：发一条极短请求（流式），返回 (ok, message, reply_preview)"""
    answer = ''
    stats = None
    for ev in stream_chat([{'role': 'user', 'content': '只回复两个字：可用'}],
                          framework='image', page='test', max_tokens=16, timeout=20):
        if ev['type'] == 'delta':
            answer += ev.get('text', '')
        elif ev['type'] == 'done':
            stats = ev.get('stats') or {}
            text = (ev.get('answer') or answer)[:100]
            msg = f'流式连通正常（TTFT {stats.get("ttft_ms", 0)} ms，输出 {stats.get("completion_tokens", 0)} tokens）'
            return True, msg, text
        elif ev['type'] == 'error':
            return False, ev.get('message') or '连接失败', ''
    return False, '模型未返回有效内容', ''


# ==================== Token 消耗统计（持久化到 instance/assistant_usage.json） ====================

_usage_lock = threading.Lock()


def _empty_usage():
    return {
        'totals': {
            'requests': 0, 'ok_requests': 0, 'error_requests': 0,
            'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0,
            'ttft_sum_ms': 0, 'ttft_n': 0, 'duration_sum_ms': 0,
            'agent_requests': 0, 'multimodal_requests': 0, 'truncated_requests': 0,
        },
        'records': [],
    }


def _load_usage():
    try:
        with open(USAGE_PATH, encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return _empty_usage()
        data.setdefault('totals', _empty_usage()['totals'])
        data.setdefault('records', [])
        return data
    except (OSError, ValueError):
        return _empty_usage()


def _save_usage(data):
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    tmp = USAGE_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, USAGE_PATH)


def record_usage(record):
    """记录一次请求的 token 消耗与 TTFT 等指标（异常不影响主流程）。"""
    try:
        with _usage_lock:
            data = _load_usage()
            totals = data['totals']
            rec = dict(record or {})
            rec.setdefault('ts', int(time.time()))
            ok = rec.get('ok', True)
            totals['requests'] = int(totals.get('requests', 0)) + 1
            totals['ok_requests' if ok else 'error_requests'] = \
                int(totals.get('ok_requests' if ok else 'error_requests', 0)) + 1
            totals['prompt_tokens'] = int(totals.get('prompt_tokens', 0)) + int(rec.get('prompt_tokens') or 0)
            totals['completion_tokens'] = int(totals.get('completion_tokens', 0)) + int(rec.get('completion_tokens') or 0)
            totals['total_tokens'] = int(totals.get('total_tokens', 0)) + int(rec.get('total_tokens') or 0)
            ttft = int(rec.get('ttft_ms') or 0)
            if ok and ttft > 0:
                totals['ttft_sum_ms'] = int(totals.get('ttft_sum_ms', 0)) + ttft
                totals['ttft_n'] = int(totals.get('ttft_n', 0)) + 1
            totals['duration_sum_ms'] = int(totals.get('duration_sum_ms', 0)) + int(rec.get('duration_ms') or 0)
            if rec.get('agent_mode'):
                totals['agent_requests'] = int(totals.get('agent_requests', 0)) + 1
            if rec.get('multimodal'):
                totals['multimodal_requests'] = int(totals.get('multimodal_requests', 0)) + 1
            if rec.get('truncated'):
                totals['truncated_requests'] = int(totals.get('truncated_requests', 0)) + 1
            records = data.get('records') or []
            records.append(rec)
            if len(records) > _MAX_RECORDS:
                records = records[-_MAX_RECORDS:]
            data['records'] = records
            _save_usage(data)
    except Exception:
        pass


def get_usage(limit=50):
    """返回 token 消耗汇总 + 最近记录（新的在前）+ 平均值。不暴露 API Key。"""
    with _usage_lock:
        data = _load_usage()
    totals = dict(data.get('totals') or {})
    records = list(data.get('records') or [])
    try:
        limit = max(1, min(200, int(limit)))
    except (TypeError, ValueError):
        limit = 50
    ttft_n = int(totals.get('ttft_n') or 0)
    requests = int(totals.get('requests') or 0)
    totals['avg_ttft_ms'] = round(totals.get('ttft_sum_ms', 0) / ttft_n, 1) if ttft_n else 0
    totals['avg_duration_ms'] = round(totals.get('duration_sum_ms', 0) / requests, 1) if requests else 0
    comp = totals.get('completion_tokens') or 0
    dur = totals.get('duration_sum_ms') or 0
    totals['avg_tokens_per_second'] = round(comp / (dur / 1000.0), 1) if comp and dur else 0
    return {'totals': totals, 'records': list(reversed(records))[:limit]}


def reset_usage():
    """清空 token 消耗统计"""
    with _usage_lock:
        _save_usage(_empty_usage())
    return True

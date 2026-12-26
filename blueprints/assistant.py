"""blueprints/assistant.py — 代码助手接口（OpenAI 兼容大模型，强制流式）

用户端端点（训练页 + 测试页共用）：
    GET  /api/assistant/status   是否可用、模型名、能力开关（不返回 Key）
    POST /api/assistant/chat     让模型解释/修复/补全/优化/回答问题（SSE 流式返回）

请求体（/chat）：
    {
      "action": "explain" | "fix" | "complete" | "optimize" | "custom"
               | "suggest_params"（训练页：给出参数建议）,
      "page": "test" | "train",           # 默认 test
      "framework": "image" | "text_generation" | ...,
      "code": "当前编辑器/输入框中的代码文本",
      "question": "自定义提问（action=custom 时使用）",
      "error": "上一次运行测试的错误输出（可选，用于 fix）",
      "images": ["data:image/jpeg;base64,..."]   # 可选，仅在管理员开启多模态时生效
    }

响应：text/event-stream，每行 `data: <JSON>\n\n`，事件类型：
    {"type":"meta",  "model","context_length","max_tokens","agent_mode","multimodal"}
    {"type":"agent", "step","tool","ok","summary"}          Agent 模式工具调用
    {"type":"delta", "text"}                                 增量文本
    {"type":"done",  "answer","stats","agent_trace"}         最终结果
    {"type":"error", "message","stats"}                      失败

管理员端点（在 admin 蓝图里：/admin/api/assistant/*），用于开启/关闭、改配置、连通性测试、
token 消耗统计。

安全：接口需要登录；不会执行模型生成的代码；API Key 仅保存在服务端，
任何响应、日志、前端都不会出现明文。
"""
import json
import time

from flask import Blueprint, request, jsonify, session, Response, stream_with_context

import ai_assistant
from blueprints.utils import login_required
from database import add_activity_log

assistant_bp = Blueprint('assistant', __name__, url_prefix='/api/assistant')

# 单次请求允许携带的最大字符数（再由上下文长度裁剪兜底）
_MAX_CODE_CHARS = 60000
_MAX_ERROR_CHARS = 4000
_MAX_QUESTION_CHARS = 4000
_MAX_IMAGES = 4
_MAX_IMAGE_CHARS = 6 * 1024 * 1024   # 单张 data URL 上限（约 4.5MB 原图）

_ACTIONS = {
    'explain': '请用中文逐段解释下面这段测试代码的作用与关键步骤（不要输出代码）。',
    'fix': '下面这段测试代码运行失败或效果不对，请先简要说明原因，再给出修复后的完整代码。',
    'complete': '请根据下面的代码，补全它未完成的部分，并输出可直接运行的完整代码。',
    'optimize': '请在保持功能的前提下，优化下面这段代码的质量与可读性，并输出完整代码。',
    'suggest_params': '请根据下面的训练任务描述，给出推荐训练参数（模型结构超参数、learning_rate、epochs、batch_size），并简要说明理由。',
}


@assistant_bp.route('/status')
@login_required
def api_status():
    """助手配置与能力状态（前端据此显示/禁用 AI 按钮、多模态附图入口等）"""
    info = ai_assistant.public_info()
    return jsonify({
        'status': 'success',
        **info,
        'mode': 'openai-compatible-stream',
    })


def _clean_images(raw):
    """校验并限制前端附带的图片（data URL）。"""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw[:_MAX_IMAGES]:
        if isinstance(item, str) and item.startswith('data:image/') \
                and len(item) <= _MAX_IMAGE_CHARS and ';base64,' in item:
            out.append(item)
    return out


@assistant_bp.route('/chat', methods=['POST'])
@login_required
def api_chat():
    data = request.get_json(silent=True) or {}
    action = str(data.get('action') or 'custom').lower()
    page = 'train' if str(data.get('page') or 'test').lower() == 'train' else 'test'
    framework = str(data.get('framework') or 'image').lower()
    code = str(data.get('code') or '')[:_MAX_CODE_CHARS]
    error_text = str(data.get('error') or '')[:_MAX_ERROR_CHARS]
    question = str(data.get('question') or '')[: _MAX_QUESTION_CHARS]
    images = _clean_images(data.get('images'))

    if not ai_assistant.is_enabled():
        return jsonify({
            'status': 'error',
            'code': 'not_configured',
            'message': '代码助手未启用：请联系管理员在「管理面板 → 🤖 代码助手」中启用并配置模型',
        }), 400

    if action == 'custom':
        if not question.strip():
            return jsonify({'status': 'error', 'message': '请输入你想问的问题'}), 400
        user_text = question.strip()
        if code.strip():
            user_text += '\n\n当前编辑器中的代码：\n' + code
        prompt = user_text
    else:
        instruction = _ACTIONS.get(action, _ACTIONS['fix'])
        if action == 'suggest_params':
            body = (code or question or '').strip()
            prompt = instruction + '\n\n训练任务描述：\n' + (body or '（用户未填写，请给出通用建议）')
            if error_text.strip():
                prompt += '\n\n最近一次训练报错：\n' + error_text
        else:
            if not code.strip():
                return jsonify({'status': 'error', 'message': '编辑器中的代码为空'}), 400
            prompt = instruction + '\n\n'
            if error_text.strip():
                prompt += '上一次运行测试的错误输出：\n' + error_text + '\n\n'
            prompt += '当前编辑器中的代码：\n' + code

    user_id = session.get('user_id')
    started = time.time()

    def generate():
        full_answer = ''
        final_answer = None
        stats = {}
        ok = True
        err_msg = ''
        try:
            for ev in ai_assistant.stream_chat(
                    [{'role': 'user', 'content': prompt}],
                    framework=framework, page=page, images=images):
                etype = ev.get('type')
                if etype == 'delta':
                    full_answer += ev.get('text', '')
                elif etype == 'done':
                    final_answer = ev.get('answer', full_answer)
                    stats = ev.get('stats') or {}
                elif etype == 'error':
                    ok = False
                    err_msg = ev.get('message', '调用失败')
                    stats = ev.get('stats') or {}
                yield 'data: ' + json.dumps(ev, ensure_ascii=False) + '\n\n'
        except Exception as e:  # noqa: BLE001
            ok = False
            err_msg = str(e)
            ev = {'type': 'error', 'message': f'服务器内部错误：{e}'}
            yield 'data: ' + json.dumps(ev, ensure_ascii=False) + '\n\n'
        finally:
            answer_text = final_answer if final_answer is not None else full_answer
            record = {
                'ts': int(time.time()),
                'user_id': str(user_id) if user_id is not None else '',
                'page': page,
                'action': action,
                'model': stats.get('model') or ai_assistant.public_info().get('model', ''),
                'ok': bool(ok),
                'prompt_tokens': int(stats.get('prompt_tokens') or 0),
                'completion_tokens': int(stats.get('completion_tokens') or 0),
                'total_tokens': int(stats.get('total_tokens') or 0),
                'ttft_ms': int(stats.get('ttft_ms') or 0),
                'duration_ms': int(stats.get('duration_ms') or int((time.time() - started) * 1000)),
                'tokens_per_second': float(stats.get('tokens_per_second') or 0),
                'agent_mode': bool(stats.get('agent_mode')),
                'agent_steps': int(stats.get('agent_steps') or 0),
                'multimodal': bool(stats.get('multimodal')),
                'truncated': bool(stats.get('truncated')),
                'context_length': int(stats.get('context_length') or 0),
                'max_tokens': int(stats.get('max_tokens') or 0),
                'chars': len(answer_text or ''),
            }
            if not ok:
                record['error'] = (err_msg or '')[:300]
            try:
                ai_assistant.record_usage(record)
            except Exception:
                pass
            if user_id is not None:
                try:
                    suffix = f'（{stats.get("total_tokens", 0)} tokens）' if ok else '（失败）'
                    add_activity_log(user_id, 'assistant',
                                     f'代码助手：{action}（{page}/{framework}）{suffix}')
                except Exception:
                    pass

    headers = {
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
    }
    return Response(stream_with_context(generate()),
                    mimetype='text/event-stream', headers=headers)

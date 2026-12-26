import time
from threading import Lock
from flask import Blueprint, request, jsonify, session
# 新增导入公共装饰器
from .utils import login_required
from database import register_user, verify_user, get_user_by_id, get_file_count, get_model_count

auth_bp = Blueprint('auth', __name__, url_prefix='/api')

# ==================== 登录防爆破（内存滑动窗口） ====================
# 同一（IP, 用户名）在 5 分钟内失败 10 次后锁定 5 分钟，防止弱口令被暴力枚举
_LOGIN_MAX_FAILS = 10
_LOGIN_WINDOW = 300
_LOGIN_LOCK_SECONDS = 300
_login_fails = {}
_login_lock = Lock()


def _client_key(username):
    ip = request.headers.get('X-Forwarded-For', request.remote_addr or '').split(',')[0].strip()
    return f'{ip}|{(username or "").lower()}'


def _is_locked(key):
    now = time.time()
    with _login_lock:
        item = _login_fails.get(key)
        if not item:
            return False
        fails, first_ts = item
        if now - first_ts > _LOGIN_WINDOW:
            _login_fails.pop(key, None)
            return False
        return fails >= _LOGIN_MAX_FAILS


def _record_fail(key):
    now = time.time()
    with _login_lock:
        fails, first_ts = _login_fails.get(key, (0, now))
        if now - first_ts > _LOGIN_WINDOW:
            fails, first_ts = 0, now
        _login_fails[key] = (fails + 1, first_ts)
        # 防止内存无限增长
        if len(_login_fails) > 10000:
            for k in list(_login_fails)[:1000]:
                _login_fails.pop(k, None)


def _clear_fail(key):
    with _login_lock:
        _login_fails.pop(key, None)

@auth_bp.route('/register', methods=['POST'])
def api_register():
    """用户注册（和原有逻辑完全一致）"""
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    
    success, message = register_user(username, password)
    
    if success:
        return jsonify({'status': 'success', 'message': message})
    else:
        return jsonify({'status': 'error', 'message': message}), 400

@auth_bp.route('/login', methods=['POST'])
def api_login():
    """用户登录（和原有逻辑完全一致）"""
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({'status': 'error', 'message': '请输入用户名和密码'}), 400

    key = _client_key(username)
    if _is_locked(key):
        return jsonify({'status': 'error', 'message': '登录失败次数过多，请 5 分钟后再试'}), 429

    success, user_id = verify_user(username, password)
    
    if success:
        _clear_fail(key)
        session.clear()
        session['user_id'] = user_id
        session['username'] = username
        session.permanent = True
        return jsonify({
            'status': 'success',
            'message': '登录成功',
            'user': {
                'id': user_id,
                'username': username
            }
        })
    else:
        _record_fail(key)
        return jsonify({'status': 'error', 'message': '用户名或密码错误'}), 401

@auth_bp.route('/user_info')
@login_required
def api_user_info():
    """获取当前用户信息（和原有逻辑完全一致）"""
    user = get_user_by_id(session['user_id'])
    if user:
        file_count = get_file_count(session['user_id'])
        model_count = get_model_count(session['user_id'])
        return jsonify({
            'status': 'success',
            'user': {
                'username': user['username'],
                'created_at': user['created_at'],
                'last_login': user['last_login'],
                'file_count': file_count,
                'model_count': model_count
            }
        })
    return jsonify({'status': 'error', 'message': '用户不存在'}), 404
import functools
from flask import session, redirect, request, jsonify
from config import Config


def login_required(f):
    """登录验证装饰器。

    页面路由未登录时重定向到 /login；/api/ 下的接口返回 401 JSON，
    避免前端 fetch 拿到整页 HTML 后 JSON 解析报错。
    """
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'status': 'error', 'message': '未登录或登录已过期'}), 401
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated

def get_current_user_id():
    """获取当前登录用户ID"""
    return session.get('user_id')

def get_current_username():
    """获取当前登录用户名"""
    return session.get('username')
import os

basedir = os.path.abspath(os.path.dirname(__file__))

# ==================== 全局常量（支持直接导入） ====================
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
TEXT_EXTENSIONS = {'.txt'}

class Config:
    # 基础配置
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-secret-key-here-change-in-production'  # 生产环境请用环境变量替换
    DEBUG = os.environ.get('DEBUG', '0').lower() in ('1', 'true', 'yes')
    
    # 目录配置
    UPLOAD_FOLDER = os.path.join(basedir, 'uploads')
    MODEL_FOLDER = os.path.join(basedir, 'models')
    TEST_DATA_FOLDER = os.path.join(basedir, 'test_data')
    
    # 上传限制
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 最大上传500MB

    # 会话安全
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    # 会话有效期（秒）
    PERMANENT_SESSION_LIFETIME = 7 * 24 * 3600

    # ==================== 代码助手（可选，OpenAI 兼容接口） ====================
    # 默认全部留空：平台不内置任何服务商 / 模型 / Key，管理员在「管理面板 → 🤖 代码助手」配置后才可使用。
    # 环境变量只是「面板保存前的初始值」，管理员保存后写入 instance/assistant_config.json 并优先生效。
    #   AI_API_BASE    OpenAI 兼容接口地址（写到 /v1），例如自建 vLLM / SGLang 或任意兼容服务
    #   AI_API_KEY     服务商颁发的 Key（仅存在服务端，不暴露给浏览器；本地/内网服务可留空）
    #   AI_API_MODEL   模型名（大小写敏感）
    #   AI_SYSTEM_PROMPT  追加在内置系统提示词之后的自定义系统提示词（可留空）
    #   AI_AGENT_MODE  是否开启 Agent 模式（模型可调用语法校验工具，多步完成）
    #   AI_MULTIMODAL  模型是否支持多模态（图片输入），开启后测试页可附图提问
    #   AI_CONTEXT_LENGTH  上下文长度（tokens），管理员面板里以 K / M 为单位填写
    #   AI_MAX_TOKENS      最大输出（tokens），管理员面板里以 K 为单位填写
    #   AI_TIMEOUT     单次请求超时（秒）
    AI_ENABLED = os.environ.get('AI_ENABLED', '0').lower() in ('1', 'true', 'yes', 'on')
    AI_API_BASE = os.environ.get('AI_API_BASE', '').strip()
    AI_API_KEY = os.environ.get('AI_API_KEY', '').strip()
    AI_API_MODEL = os.environ.get('AI_API_MODEL', '').strip()
    AI_SYSTEM_PROMPT = os.environ.get('AI_SYSTEM_PROMPT', '')
    AI_AGENT_MODE = os.environ.get('AI_AGENT_MODE', '0').lower() in ('1', 'true', 'yes', 'on')
    AI_MULTIMODAL = os.environ.get('AI_MULTIMODAL', '0').lower() in ('1', 'true', 'yes', 'on')
    AI_CONTEXT_LENGTH = int(os.environ.get('AI_CONTEXT_LENGTH', '32768'))
    AI_MAX_TOKENS = int(os.environ.get('AI_MAX_TOKENS', '2048'))
    AI_TIMEOUT = float(os.environ.get('AI_TIMEOUT', '120'))

# 生产环境可切换为ProductionConfig
class ProductionConfig(Config):
    DEBUG = False
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-production-secret-key'
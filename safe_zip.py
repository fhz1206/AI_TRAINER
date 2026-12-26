"""safe_zip.py — 安全解压工具

ZIP 压缩包直接 `zipfile.extractall()` 存在「Zip Slip」路径穿越风险：
攻击者可在包内放入 `../` 或绝对路径的成员，覆盖项目目录、覆盖 uploads 外的任意文件。
本模块提供统一的 `safe_extractall()`：逐个校验成员的真实落地路径必须位于目标目录内，
并限制成员总数与解压后总大小，防止压缩炸弹。
"""
import os
import zipfile

# 压缩包解压后的总大小上限（默认 2GB，可按需调整）
MAX_TOTAL_UNCOMPRESSED = 2 * 1024 * 1024 * 1024
# 成员数量上限
MAX_MEMBERS = 200000


class ZipSafetyError(ValueError):
    """压缩包不安全或过大"""


def safe_extractall(zip_path_or_file, dest_dir, max_bytes=MAX_TOTAL_UNCOMPRESSED,
                    max_members=MAX_MEMBERS):
    """将 ZIP 安全解压到 dest_dir。

    参数:
        zip_path_or_file: 文件路径(str) 或 已打开/已 seek(0) 的 file-like 对象
        dest_dir: 目标目录（不存在会被创建）
    返回: 解压的文件成员数量(int)
    异常: zipfile.BadZipFile / ZipSafetyError
    """
    dest_dir = os.path.abspath(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    dest_prefix = dest_dir + os.sep

    with zipfile.ZipFile(zip_path_or_file, 'r') as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ZipSafetyError(f'压缩包成员过多（{len(infos)} > {max_members}）')
        total = sum(max(i.file_size, 0) for i in infos)
        if total > max_bytes:
            raise ZipSafetyError(
                f'压缩包解压后过大（{total / 1024 / 1024:.1f} MB > {max_bytes / 1024 / 1024:.1f} MB）')

        # 第一遍：校验所有成员路径，发现异常立即拒绝，避免半解压状态
        for info in infos:
            name = info.filename.replace('\\', '/')
            if name.startswith('/') or (len(name) > 1 and name[1] == ':'):
                raise ZipSafetyError(f'压缩包包含绝对路径成员: {info.filename!r}')
            parts = [p for p in name.split('/') if p not in ('', '.')]
            if any(p == '..' for p in parts):
                raise ZipSafetyError(f'压缩包包含路径穿越成员: {info.filename!r}')
            target = os.path.abspath(os.path.join(dest_dir, *parts)) if parts else dest_dir
            if target != dest_dir and not target.startswith(dest_prefix):
                raise ZipSafetyError(f'压缩包成员越界: {info.filename!r}')
            # 符号链接成员一律拒绝
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ZipSafetyError(f'压缩包含符号链接成员: {info.filename!r}')

        # 第二遍：按字节流拷贝解压（不信任 ZipInfo 上的路径）
        count = 0
        written = 0
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename.replace('\\', '/')
            parts = [p for p in name.split('/') if p not in ('', '.')]
            if not parts:
                continue
            target = os.path.join(dest_dir, *parts)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info, 'r') as src, open(target, 'wb') as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise ZipSafetyError('压缩包解压后体积超限')
                    dst.write(chunk)
            count += 1
        return count

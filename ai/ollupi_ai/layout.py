"""Per-user paths and first-use installation from a trusted model volume."""

import os
import pwd
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import cache

SOURCE_FILE = cache.LOCAL_HOME / "config/model-home"
DIRECTORIES = ("models", "runtime", "cache", "config", "logs", "benchmarks", "learning")


def model_home():
    source = os.getenv("AI_HOME")
    if not source:
        try:
            source = SOURCE_FILE.read_text().rstrip("\n")
        except FileNotFoundError:
            pass
    return Path(source or "~/AI-Models").expanduser().resolve()


def install_root():
    root = model_home()
    if os.getenv("AI_HOME") or SOURCE_FILE.exists() or root.exists():
        return root
    return (cache.LOCAL_HOME / "originals").resolve()


def check_source(root):
    if (root / "models").resolve() == cache.ROOT.resolve():
        raise ValueError("原件和缓存不能共用 models 目录，请用 ai init 指定独立的模型原件目录。")


def directories():
    base = cache.LOCAL_HOME
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    if base.is_symlink() or base.stat().st_dev != Path.home().stat().st_dev:
        raise ValueError(f"本机数据目录应位于用户目录所在的磁盘  {base}")
    for name in DIRECTORIES:
        path = base / name
        if path.is_symlink():
            raise ValueError(f"本机数据目录不能是符号链接  {path}")
        path.mkdir(mode=0o700, exist_ok=True)


def splash_paths():
    """Splash uses fixed OS paths. Leave pre-existing installations alone."""

    def link(path, destination):
        if not os.path.lexists(path):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            destination.mkdir(mode=0o700, exist_ok=True)
            try:
                path.symlink_to(destination, target_is_directory=True)
            except FileExistsError:
                pass

    if sys.platform != "darwin":
        return
    base = cache.LOCAL_HOME
    link(Path.home() / "Library/Application Support/Splash", base / "config/Splash")
    # The OS cache directory belongs to the login user even when HOME is overridden.
    if Path.home().resolve() == Path(pwd.getpwuid(os.getuid()).pw_dir).resolve():
        folder = subprocess.check_output(
            ["/usr/bin/getconf", "DARWIN_USER_CACHE_DIR"], text=True
        ).strip()
        if Path(folder).is_absolute():
            link(Path(folder) / "splash-ane", base / "cache/splash-ane")


def initialize(args, dry):
    if len(args) > 1 or (args and not args[0].strip()):
        raise ValueError("用法  ai init [模型原件目录]")
    root = Path(args[0]).expanduser().resolve() if args else install_root()
    check_source(root)
    if "\n" in str(root) or (root.exists() and not (root / "models").is_dir()):
        raise ValueError(f"请指定包含 models 的原件目录  {root}")
    if not dry:
        directories()
        splash_paths()
        with tempfile.TemporaryDirectory(dir=SOURCE_FILE.parent) as tmp:
            pending = Path(tmp) / "model-home"
            pending.write_text(f"{root}\n")
            pending.replace(SOURCE_FILE)
    print("预览，不写盘" if dry else "已配置", cache.LOCAL_HOME)
    print("模型原件 ", root)
    if not (root / "models").is_dir():
        print("原件目录当前不可用。首次准备模型前请连接模型盘并检查路径。")
    if os.getenv("AI_HOME") and root != model_home():
        print("当前 AI_HOME 优先于已保存路径。取消该变量后使用配置。")


def check_runtime(runtime):
    for name in ("install/launcher.py", "engine/splash", "python/bin/python3"):
        path = runtime / name
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise ValueError(f"找不到完整的 Splash 运行时  {path}，请检查模型盘或 ai init 配置。")
        if name != "install/launcher.py" and not os.access(path, os.X_OK):
            raise ValueError(f"运行时文件不可执行  {path}")


def publish_runtime(stage, runtime):
    dest = stage.resolve()
    for path in stage.rglob("*"):
        if path.is_symlink() and (
            path.readlink().is_absolute() or not path.resolve(strict=True).is_relative_to(dest)
        ):
            raise ValueError(f"运行时链接指向包外文件  {path}")
    check_runtime(stage)
    stage.rename(runtime)


def install_v6(root, runtime, manifest, names, dry):
    """Stage complete files on the destination volume. Never replace a local release."""
    source = root / "runtime" / runtime.name
    checksum = root / manifest.relative_to(cache.LOCAL_HOME.resolve())
    need_runtime = not runtime.exists()
    need_manifest = not manifest.exists()
    if not need_runtime and not need_manifest:
        return
    check_runtime(source if need_runtime else runtime)
    if need_manifest:
        if not checksum.is_file():
            raise ValueError(f"请连接模型盘，缺少校验清单  {checksum}")
        contents = checksum.read_bytes()
        hashes = set()
        for line in contents.decode().splitlines():
            if not line.strip():
                continue
            fields = line.split(maxsplit=1)
            if len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
                raise ValueError(f"校验清单格式无效  {checksum}")
            hashes.add(fields[1])
        if not set(names) <= hashes:
            raise ValueError(f"缺少 v6 分片校验记录  {checksum}")
    if dry:
        print("预览  首次准备 v6 运行时和校验清单，不写盘", file=sys.stderr)
        return
    directories()
    splash_paths()
    with cache.writer(), tempfile.TemporaryDirectory(dir=cache.LOCAL_HOME) as tmp:
        if need_runtime and not runtime.exists():
            size = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
            if shutil.disk_usage(cache.LOCAL_HOME).free < cache.RESERVE + size:
                raise ValueError("安装 Splash 后无法保留 25 GiB 空间，请释放空间或设置 AI_PERFORMANCE_HOME。")
            stage = Path(tmp) / runtime.name
            shutil.copytree(source, stage, symlinks=True)
            publish_runtime(stage, runtime)
            print(f"已安装 Splash  {runtime}", file=sys.stderr)
        if need_manifest and not manifest.exists():
            pending = Path(tmp) / "SHA256SUMS"
            pending.write_bytes(contents)
            manifest.parent.mkdir(parents=True, exist_ok=True)
            pending.rename(manifest)

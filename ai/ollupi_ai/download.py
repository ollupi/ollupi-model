"""Pinned, resumable downloads for the Qwen4 v6 installation."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import cache, layout
from .settings import CACHE, ROOT, V6, V6_HOME, V6_MANIFEST

VERSION = "1.9.2"
RUNTIME = f"splash-{VERSION}-arm64-macos26"
HF = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
TARGET = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd"
DRAFT = "incoai/Qwen4-35B-A3B-DFlash2/resolve/c57d1bbcaafd9d1f76926faeec721d46328d4272"
VISION = "unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad"
SHARDS = CACHE["qwen4-v6"].files
MODEL_DIR = V6.parent.relative_to(ROOT)


@dataclass(frozen=True)
class Asset:
    path: Path
    url: str
    size: int
    digest: str


SPLASH = Asset(
    Path(RUNTIME + ".tar.gz"),
    f"https://github.com/incoai/splash/releases/download/{VERSION}/{RUNTIME}.tar.gz",
    127448180,
    "1fd96f5e4d5b213935544f7e42aefe32bd24be57c0cc1a780292638e532b419c",
)
MODELS = (
    Asset(MODEL_DIR / SHARDS[0], f"{HF}/{TARGET}/{SHARDS[0]}", 22629933344,
          "75b95aff33b71cbe5d90eb971aa3e98864f77eb46bb27321ff096f10f5f51135"),
    Asset(MODEL_DIR / SHARDS[1], f"{HF}/{TARGET}/{SHARDS[1]}", 12800286912,
          "e9fc67c0527a3c4f3e38f58da39378a276bd32f9b4583968964c75e45ac0b1f4"),
    Asset(Path("models/splash-dflash2/config.json"), f"{HF}/{DRAFT}/config.json", 2072,
          "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    Asset(Path("models/splash-dflash2/model.safetensors"), f"{HF}/{DRAFT}/model.safetensors",
          790326328, "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"),
    Asset(Path("models/qwen4/mmproj-BF16.gguf"), f"{HF}/{VISION}/mmproj-BF16.gguf", 902822144,
          "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e"),
)


def urls(url):
    if not url.startswith(HF + "/"):
        return [url]
    endpoint = os.getenv("HF_ENDPOINT", "").rstrip("/")
    if endpoint and not endpoint.startswith("https://"):
        raise ValueError("HF_ENDPOINT 需要使用 HTTPS")
    return [host + url[len(HF):] for host in ([endpoint] if endpoint else [HF, MIRROR])]


def verified(path, asset):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size:
        return False
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest() == asset.digest


def partial(path):
    return path.with_name(path.name + ".ollupi-part")


def fetch(root, asset):
    path = root / asset.path
    if os.path.lexists(path):
        print(f"校验已有文件  {path.name}", flush=True)
        if not verified(path, asset):
            raise ValueError(f"已有文件与安装版本不符，已保留原文件  {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial(path)
    if tmp.is_symlink() or (tmp.exists() and (not tmp.is_file() or tmp.stat().st_nlink != 1)):
        raise ValueError(f"下载临时路径异常  {tmp}")
    sources = urls(asset.url)
    for attempt in range(3):
        url = sources[attempt % len(sources)]
        done = tmp.stat().st_size if tmp.exists() else 0
        if done < asset.size:
            print(f"下载  {path.name}  {done:,} / {asset.size:,} 字节  {url.split('/')[2]}", flush=True)
            result = subprocess.run([
                "/usr/bin/curl", "-q", "--fail", "--location", "--proto", "=https",
                "--connect-timeout", "12", "--speed-limit", "1024", "--speed-time", "90",
                "--progress-bar" if sys.stderr.isatty() else "--silent", "--show-error",
                "--continue-at", "-", "--output", str(tmp), url,
            ])
            if result.returncode and (not tmp.exists() or tmp.stat().st_size < asset.size):
                continue
        if not tmp.exists() or tmp.stat().st_size < asset.size:
            continue
        if not verified(tmp, asset):
            tmp.unlink()
            raise ValueError(f"SHA-256 校验失败，已移除损坏的临时下载  {path.name}")
        if os.path.lexists(path):
            raise ValueError(f"下载期间目标文件已出现，未覆盖  {path}")
        tmp.rename(path)
        return path
    raise ValueError(f"下载中断，重新执行可续传  {path.name}")


def check_space(root, assets, extra=0):
    parent = root
    while not parent.exists():
        parent = parent.parent
    remaining = extra
    for asset in assets:
        path = root / asset.path
        if path.exists():
            continue
        tmp = partial(path)
        remaining += max(0, asset.size - (tmp.stat().st_size if tmp.is_file() else 0))
    reserve = cache.RESERVE if parent.stat().st_dev == Path.home().stat().st_dev else 0
    if remaining and shutil.disk_usage(parent).free < remaining + reserve:
        raise ValueError(
            f"{root} 空间不足，需写入 {remaining/cache.GIB:.2f} GiB，"
            f"另保留 {reserve/cache.GIB:.0f} GiB。可指定其他模型盘。"
        )


def install_splash(root, dry):
    dest = V6_HOME / "runtime" / RUNTIME
    if dest.exists():
        layout.check_runtime(dest)
        print(f"Splash {VERSION} 已安装  {dest}")
        return
    src = root / "runtime" / RUNTIME
    print(f"安装 Splash {VERSION}  {src if src.is_dir() else SPLASH.url}  →  {dest}")
    if dry:
        return
    if platform.machine() != "arm64" or int(platform.mac_ver()[0].split(".")[0] or 0) < 26:
        raise ValueError("此 Splash 发布包需要 Apple Silicon 和 macOS 26 或更新版本。")
    downloads = cache.LOCAL_HOME / "cache/downloads"
    use_source = src.is_dir()
    if use_source:
        layout.check_runtime(src)
        check_space(dest.parent, (), sum(p.stat().st_size for p in src.rglob("*") if p.is_file()))
    else:
        check_space(downloads, [SPLASH], 450 << 20)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / RUNTIME
        if use_source:
            shutil.copytree(src, stage, symlinks=True)
        else:
            archive = fetch(downloads, SPLASH)
            subprocess.run(["/usr/bin/tar", "-xzf", archive, "-C", tmp], check=True)
        layout.publish_runtime(stage, dest)
    if not use_source:
        archive.unlink()


def check_manifest(path):
    if not path.exists():
        return
    records = {line[1]: line[0] for row in path.read_text().splitlines()
               if len(line := row.split(maxsplit=1)) == 2}
    if any(records.get(asset.path.name) != asset.digest for asset in MODELS[:2]):
        raise ValueError(f"已有校验清单指向其他模型，未覆盖  {path}")


def write_manifest(path):
    if path.exists():
        check_manifest(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "SHA256SUMS"
        pending.write_text("".join(f"{a.digest}  {a.path.name}\n" for a in MODELS[:2]))
        pending.rename(path)


def download_models(root, dry):
    root = root.resolve()
    manifest = root / MODEL_DIR / "SHA256SUMS"
    check_manifest(manifest)
    check_manifest(V6_MANIFEST)
    print(f"Qwen4 v6 · AD-IQ4_XS + DFlash2 + BF16 视觉  →  {root / 'models'}")
    if dry:
        for a in MODELS:
            print("校验" if (root / a.path).exists() else "下载", a.path, a.size, a.url)
        return
    for a in MODELS:
        if not (root / a.path).resolve().is_relative_to(root):
            raise ValueError(f"目标路径超出原件目录  {root / a.path}")
    check_space(root, MODELS)
    for a in MODELS:
        fetch(root, a)
    write_manifest(manifest)
    write_manifest(V6_MANIFEST)
    print("模型校验通过  5 个文件")


def command(args, dry):
    usage = "用法  ai install [splash]  ·  ai install --source 原件目录  ·  ai download qwen4-v6"
    explicit = len(args) == 3 and args[:2] == ["install", "--source"]
    splash = args == ["install", "splash"]
    full = args == ["install"] or explicit
    if not (splash or full or args in (["download"], ["download", "qwen4-v6"], ["download", "qwen4"])):
        raise ValueError(usage)
    root = layout.install_root()
    if explicit:
        if not args[2].strip():
            raise ValueError(usage)
        root = Path(args[2]).expanduser().resolve()
        if os.getenv("AI_HOME") and root != ROOT:
            raise ValueError("AI_HOME 和 --source 不一致，请取消 AI_HOME 或使用同一路径。")
    layout.check_source(root)
    if not dry:
        if not splash and root.is_relative_to("/Volumes"):
            if len(root.parts) < 3 or not Path(*root.parts[:3]).is_mount():
                if not full or explicit or cache.location(CACHE["qwen4-v6"]) != "full":
                    raise ValueError(f"请先挂载模型盘  {root}")
        layout.directories()
        layout.splash_paths()
        with cache.handle(cache.LOCAL_HOME / "config/download.lock") as lock:
            if not cache.acquire(lock, True):
                raise ValueError("正在安装或下载，请等待已有任务完成。")
            return execute(root, full, splash, explicit, dry)
    return execute(root, full, splash, explicit, dry)


def execute(root, full, splash, explicit, dry):
    if full or splash:
        install_splash(root, dry)
    if splash:
        return
    model = CACHE["qwen4-v6"]
    if full and not explicit and not (root / "models").exists() and cache.location(model) == "full":
        print("原件盘未连接，已复用校验过的本机完整缓存。")
    else:
        download_models(root, dry)
        layout.initialize([str(root)], dry)
    if dry:
        print("预览完成，未写盘")
    elif full:
        print("准备完成  运行 ai qwen4 stable 启动服务")
    else:
        print("下载完成")

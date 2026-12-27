"""Local paths, installed Splash version and model profiles."""

import os
from pathlib import Path

from . import cache, layout, learning

ROOT = layout.model_home()
ADAPTERS = Path(__file__).resolve().parent / "adapters"
MODELS = ROOT / "models"
HOST = "127.0.0.1"
CHAT = os.getenv("PORT") or "9931"
OMNI = os.getenv("ASR_PORT") or "9933"
SWIFT = os.getenv("ASR_PORT") or "9932"
MAIN = MODELS / "qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
V6 = MODELS / "qwen4-atomic-v6/AD-IQ4_XS/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
MAIN_RUNTIME = ROOT / "runtime/splash-1.9.0-arm64-macos26"
# An explicit override keeps legacy, manually managed installations working.
V6_AUTO = "AI_PERFORMANCE_HOME" not in os.environ
V6_HOME = Path(os.getenv("AI_PERFORMANCE_HOME", str(cache.LOCAL_HOME)) or ROOT).expanduser().resolve()
V6_LOCAL = V6_HOME != ROOT
V6_KV = cache.LOCAL_HOME / "cache/splash-kv" / f"v6-{CHAT}"
# Existing installations may only have the previous bundle on the source volume.
V6_VERSIONS = ("1.9.2", "1.9.1")
V6_VERSION = next(
    (
        v
        for home in ((V6_HOME, ROOT) if V6_AUTO else (V6_HOME,))
        for v in V6_VERSIONS
        if (home / f"runtime/splash-{v}-arm64-macos26").is_dir()
    ),
    V6_VERSIONS[0],
)
V6_RUNTIME = V6_HOME / f"runtime/splash-{V6_VERSION}-arm64-macos26"
V6_LEARNING = learning.active(V6_VERSION, V6_AUTO)
V6_ENGINE = learning.RUNTIME if V6_LEARNING else V6_RUNTIME
V6_ENV = {
    "SPLASH_DATA_DIR": str(V6_HOME / f"cache/splash-{V6_VERSION}-atomic-v6"),
    "HF_HUB_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONPATH": str(V6_ENGINE),
    **({"SPLASH_LEARNING_DIR": str(learning.DIRECTORY)} if V6_LEARNING else {}),
}
VISION = MODELS / "qwen4/mmproj-BF16.gguf"
DRAFT = MODELS / "splash-dflash2"
SPEECH = MODELS / "Qwen3-ASR-0.6B-6bit/model.safetensors"
V6_MANIFEST = V6_HOME / V6.relative_to(ROOT).with_name("SHA256SUMS")
CACHE = cache.catalog(
    MODELS,
    MAIN,
    V6,
    local_manifest=V6_MANIFEST if V6_LOCAL else None,
)


def prepare_v6(dry):
    if V6_AUTO:
        layout.install_v6(ROOT, V6_RUNTIME, V6_MANIFEST, CACHE["qwen4-v6"].files, dry)


def chat_extras(target):
    """v6's draft and projector share the GGUF lease and eviction lifetime."""
    if V6_LOCAL and target == CACHE["qwen4-v6"].target(True):
        return target.parent / "splash-dflash2", target.parent / "qwen4/mmproj-BF16.gguf"
    return DRAFT, VISION


V6_MODES = {
    "performance": ("日常性能（推荐）", 20),
    "turbo": ("极速", 22),
    "stable": ("稳定", 18),
    "saver": ("节省", 16),
}
V6_IDLE_SECONDS = 120
V6_DISK_GIB = 8
# name -> display name, context, memory limit, vision, idle time
PROFILES = {
    "vision": ("均衡识图    Splash 1.9", "128K", "18G", True, "2m"),
    **{
        key: (
            f"{title} · Splash {V6_VERSION} · AtomicChat v6",
            "128K",
            f"{gib}G",
            True,
            f"{V6_IDLE_SECONDS}s",
        )
        for key, (title, gib) in V6_MODES.items()
    },
    "text": ("纯文本      Splash 1.9", "128K", "16G", False, "2m"),
    "low": ("低内存文本  Splash 1.9", "64K", "14G", False, "2m"),
    "balanced": ("均衡识图    Splash", "128K", "18G", True, "2m"),
    "eco": ("省内存文本  Splash", "64K", "16G", False, "1m"),
    "auto": ("纯文本      Splash", "128K", None, False, None),
}
MEDIA = {"image": "生成图片", "video": "生成视频", "h3": "生成有声视频"}
GROUPS = [
    (
        "Qwen4-35B-A3B  ·  Q4",
        {
            k: f"{title}   {ctx:>4}   {limit or '自动'}"
            for k, (title, ctx, limit, _, _) in PROFILES.items()
        },
    ),
    (
        "语音与转写",
        {
            "dual": "Qwen4 文本 128K + Qwen3-ASR   14G",
            "asr": "Qwen3-ASR  ·  SGLang-Omni",
            "swift": "Qwen3-ASR  ·  Swift 备用",
            "transcribe": "语音文件转文字",
        },
    ),
    (
        "图片与视频",
        {
            "image": "Qwen Image 2.1 Turbo  ·  图片",
            "video": "Wan 2.2  ·  无声视频",
            "h3": "FastH3  ·  有声视频",
        },
    ),
]
KEYS = [key for _, group in GROUPS for key in group]

CHAT_NAME = "Qwen4-35B-A3B · UD-Q4_K_XL"
V6_NAME = "Qwen4-35B-A3B · AtomicChat v6 AD-IQ4_XS"
SPEECH_NAME = SPEECH.parent.name
GENERATORS = {
    "qwen-image": ("image", "Qwen Image 2.1 Turbo", "qwen_image_2.1_turbo_i4x.ckpt"),
    "wan": ("video", "Wan 2.2 5B", "wan_v2.2_5b_ti2v_q8p.ckpt"),
    "fasth3": (
        "h3",
        "MiniMax H3 · FastH3",
        "mmh3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    ),
}

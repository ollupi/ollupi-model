"""Local paths and model profiles. No disk access required for help."""

import os
from pathlib import Path

from . import cache

ROOT = Path(os.environ.get("AI_HOME") or "~/AI-Models").expanduser().resolve()
ADAPTERS = Path(__file__).resolve().parent / "adapters"
MODELS = ROOT / "models"
HOST = "127.0.0.1"
CHAT = os.getenv("PORT") or "9931"
OMNI = os.getenv("ASR_PORT") or "9933"
SWIFT = os.getenv("ASR_PORT") or "9932"
MAIN = MODELS / "qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
V6 = MODELS / "qwen4-atomic-v6/AD-IQ4_XS/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf"
V6_RUNTIME = ROOT / "runtime/splash-1.9.1-arm64-macos26"
V6_ENV = {
    "SPLASH_DATA_DIR": str(ROOT / "cache/splash-1.9.1-atomic-v6"),
    "HF_HUB_OFFLINE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONPATH": str(V6_RUNTIME),
}
VISION = MODELS / "qwen4/mmproj-BF16.gguf"
DRAFT = MODELS / "splash-dflash2"
LORA = MODELS / "qwen4-uncensored/Qwen4-35B-A3B-Uncensored-LoRA.gguf"
LORA_SPLASH = LORA.parent / "splash-pr1419/Qwen4-35B-A3B-Uncensored-alpha1.8.gguf"
PR1419 = ROOT / "runtime/splash-1.9.1-pr1419/run"
SPEECH = MODELS / "Qwen3-ASR-0.6B-6bit/model.safetensors"
CACHE = cache.catalog(MODELS, MAIN, V6)
# name -> display name, context, memory limit, vision, idle time
PROFILES = {
    "vision": ("均衡识图    Splash 1.9", "128K", "18G", True, "2m"),
    "performance": (
        "性能识图    Splash 1.9.1 · AtomicChat v6 AD-IQ4_XS",
        "128K",
        None,
        True,
        "10m",
    ),
    "text": ("纯文本      Splash 1.9", "128K", "16G", False, "2m"),
    "low": ("低内存文本  Splash 1.9", "64K", "14G", False, "2m"),
    "balanced": ("均衡识图    Splash 1.8", "128K", "18G", True, "2m"),
    "eco": ("省内存文本  Splash 1.8", "64K", "16G", False, "1m"),
    "auto": ("纯文本      Splash 1.8", "128K", None, False, None),
}
MEDIA = {"image": "生成图片", "video": "生成视频", "h3": "生成有声视频"}
GROUPS = [
    (
        "Qwen4-35B-A3B  ·  Q4",
        {
            **{
                k: f"{title}   {ctx:>4}   {limit or '自动'}"
                for k, (title, ctx, limit, _, _) in PROFILES.items()
            },
            "lora": "LoRA 1.8    llama.cpp     64K   纯文本",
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

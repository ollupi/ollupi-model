"""Inspect native speculative decoding checkpoints without reading any request text."""

import hashlib
import os
import struct

from .cache import LOCAL_HOME

RUNTIME = LOCAL_HOME / "runtime/splash-1.9.2-router-arm64-macos26"
DIRECTORY = LOCAL_HOME / "learning/qwen4-v6/splash-1.9.2"
ENABLED = LOCAL_HOME / "config/router-enabled"


def active(version, automatic):
    default = "on" if ENABLED.is_file() else "off"
    return (
        version == "1.9.2" and automatic
        and os.getenv("AI_ROUTER", default) == "on"
        and (RUNTIME / "router-build.json").is_file()
        and os.access(RUNTIME / "engine/splash", os.X_OK)
    )


def inspect(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024:
        raise ValueError("invalid file")
    data = path.read_bytes()
    if len(data) < 4800 or hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError("invalid checksum")
    magic, cycles, resumes, greedy, sampled, fingerprint = struct.unpack_from("<8sQQII64s", data)
    if (magic != b"SPLRT001" or fingerprint != path.stem.encode() or max(greedy, sampled) > 4096
            or len(data) != 4800 + 10 * (greedy + sampled)):
        raise ValueError("unknown format")
    # Count only the marginal (Unknown) cells, since the other cells overlap.
    offset = 96
    evidence = []
    for labels in (greedy, sampled):
        offset += 32 + labels * 10
        evidence.append(sum(struct.unpack_from("<d", data, offset + 16*i + 8)[0]
                            for i in range(3, 144, 4)))
        offset += 144 * 16
    return cycles, resumes, greedy, sampled, *evidence


def command(args, dry, version, automatic):
    if args in (["on"], ["off"]):
        if args == ["on"] and not (RUNTIME / "router-build.json").is_file():
            raise ValueError("未安装带学习功能的本机 Splash 引擎")
        if dry:
            print("预览，不写盘  ai learning", args[0])
            return
        if args == ["on"]:
            ENABLED.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            ENABLED.touch(mode=0o600)
        else:
            ENABLED.unlink(missing_ok=True)
        print("配置在下次启动生效。关闭后保留学习文件。")
    elif args:
        raise ValueError("用法  ai learning [on|off]")
    print("下次启动  " + ("本机学习版" if active(version, automatic) else "标准版"))
    print(f"学习目录  {DIRECTORY}")
    files = sorted(DIRECTORY.glob("*.router"))
    if not files:
        print("尚无学习记录")
    for path in files:
        try:
            cycles, resumes, greedy, sampled, lookup_greedy, lookup_sampled = inspect(path)
        except (OSError, ValueError):
            print(f"  {path.name}  文件无效，将从初始参数开始")
            continue
        print(f"  {path.stem[:12]}  已保存 {cycles} 轮 · 重启后续写 {resumes} 次")
        print(f"  草稿反馈窗口  贪心 {greedy}/4096 · 采样 {sampled}/4096 · 拟合周期 {cycles // 64}")
        print(f"  历史匹配反馈（衰减加权）  贪心 {lookup_greedy:.1f} · 采样 {lookup_sampled:.1f}")

"""Shared bounded cache for ai. Originals always remain on the model volume."""

import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

GIB = 1 << 30
RESERVE = 25 * GIB
DEFAULT_LIMIT = 40 * GIB
ROOT = Path.home() / "Library/Caches/ollupi-ai"
_leases = []  # inherited across exec by the running launcher/server


def log(message):
    print(message, file=sys.stderr, flush=True)


def shards(first):
    return first, first.with_name(first.name.replace("00001-of-", "00002-of-"))


def stamp(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


@dataclass(frozen=True)
class Model:
    key: str
    source: Path
    files: tuple
    split: bool = False
    manifest: Path = None

    @property
    def folder(self):
        return ROOT / self.key

    def target(self, cached):
        base = self.folder if cached else self.source
        return base / self.files[0] if self.split else base

    def policy(self, requested=None):
        value = requested or os.environ.get("AI_SSD_CACHE", "ple" if self.split else "full").lower()
        if value not in ("ple", "full", "off"):
            raise ValueError("可选策略 ple、full、off")
        if value == "ple" and not self.split:
            if requested:
                raise ValueError(f"{self.key} 没有 PLE 分片")
            return "full"
        return value

    def hashes(self):
        if not self.manifest:
            return {}
        if self.key == "fasth3":
            return {name: sha for _, name, _, sha in json.loads(self.manifest.read_text())}
        return {
            name: digest
            for digest, name in (
                line.split(maxsplit=1)
                for line in self.manifest.read_text().splitlines()
                if line.strip()
            )
        }


def catalog(models, main, v6):
    def gguf(key, first, manifest=None):
        return Model(key, first.parent, tuple(p.name for p in shards(first)), True, manifest)

    entries = [
        gguf("qwen4-v6", v6, v6.with_name("SHA256SUMS")),
        gguf("qwen4", main),
        Model(
            "qwen3-asr",
            models / "Qwen3-ASR-0.6B-6bit",
            (
                "model.safetensors",
                "config.json",
                "generation_config.json",
                "merges.txt",
                "model.safetensors.index.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "chat_template.json",
            ),
        ),
        Model(
            "qwen-image",
            models,
            (
                "qwen_image_2.1_turbo_i4x.ckpt",
                "custom.json",
                "qwen_image_2.1_vae_f16.ckpt",
                "qwen_3_vl_8b_instruct_i8x.ckpt",
            ),
        ),
        Model(
            "wan",
            models,
            (
                "wan_v2.2_5b_ti2v_q8p.ckpt",
                "umt5_xxl_encoder_q8p.ckpt",
                "umt5_xxl_encoder_q8p.ckpt-tensordata",
                "wan_v2.2_video_vae_f16.ckpt",
            ),
        ),
        Model(
            "fasth3",
            models / "mmh3",
            (
                "patches/minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors",
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "vae/minimax_h3_audio_vae_fp32.safetensors",
            ),
            manifest=models.parent / "runtime/h3/manifest.json",
        ),
    ]
    return {entry.key: entry for entry in entries}


def validate_tree(m):
    # Only known relative paths from the catalog can be written or evicted.
    if (
        ROOT.is_symlink()
        or m.folder.is_symlink()
        or any((m.folder / p).parent.is_symlink() for p in m.files)
    ):
        raise ValueError(f"缓存目录不能是符号链接  {m.key}")
    if ROOT.exists() and ROOT.stat().st_dev != Path.home().stat().st_dev:
        raise ValueError("缓存目录必须和用户目录在同一磁盘")


def handle(path):
    return os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+")


@contextmanager
def writer(wait=True):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ROOT.is_symlink() or ROOT.stat().st_dev != Path.home().stat().st_dev:
        raise ValueError("内置缓存路径异常")
    with handle(ROOT / ".manager.lock") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                raise ValueError("正在准备缓存，请稍后再试") from None
            log("正在等待已有复制完成，随后复用已校验的分片…")
            fcntl.flock(guard, fcntl.LOCK_EX)
        yield


def acquire(file, exclusive):
    try:
        fcntl.flock(file, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def limit():
    try:
        value = int((ROOT / "limit").read_text())
    except FileNotFoundError:
        return DEFAULT_LIMIT
    if value <= 0:
        raise ValueError("缓存上限无效")
    return value


def record(m):
    try:
        data = json.loads((m.folder / "verified.json").read_text())
        return data if isinstance(data, dict) else {}
    except (ValueError, FileNotFoundError):
        return {}


def valid_file(m, name, meta, hashes):
    entry = meta.get(name)
    path = m.folder / name
    if not isinstance(entry, list) or len(entry) != 3 or path.is_symlink() or not path.is_file():
        return False
    return (
        (not m.manifest or hashes.get(name) == entry[0])
        and entry[1] == stamp(m.source / name)
        and entry[2] == stamp(path)
        and entry[1][0] == entry[2][0]
    )


def location(m):
    try:
        validate_tree(m)
        if not m.folder.is_dir():
            return None
        hashes, meta = m.hashes(), record(m)
        policy = "full"
        for name in m.files:
            path = m.folder / name
            if m.split and name == m.files[0] and path.is_symlink():
                if not path.samefile(m.source / name):
                    return None
                policy = "ple"
            elif not valid_file(m, name, meta, hashes):
                return None
        return policy
    except (OSError, ValueError, TypeError):
        return None


def size(m):
    validate_tree(m)
    return sum(
        (m.folder / name).stat().st_size
        for name in m.files
        if not (m.folder / name).is_symlink() and (m.folder / name).is_file()
    )


def used_at(m):
    try:
        return (m.folder / "verified.json").lstat().st_mtime_ns
    except FileNotFoundError:
        return 0


def remove(m):
    validate_tree(m)
    for name in (*m.files, "verified.json", "verified.partial"):
        (m.folder / name).unlink(missing_ok=True)


def partials(m):
    for name in m.files:
        yield m.folder / (name + ".partial")


def reclaim(models, maximum, requested=0, replacing=None, final_size=0):
    """Under the writer lock. Plan first so an impossible fit evicts nothing."""
    if final_size > maximum:
        raise ValueError(f"需要 {final_size / GIB:.2f} GiB，超过缓存上限 {maximum / GIB:g} GiB")
    total = sum(size(m) for m in models.values())
    # The cap is on committed models. Also reserve physical room for verified
    # replacements while the previous version still exists.
    net = final_size - (size(replacing) if replacing else 0)
    shortage = max(total + net - maximum, RESERVE + requested - shutil.disk_usage(ROOT).free)
    if shortage <= 0:
        return
    victims = []
    with ExitStack() as locks:
        for m in sorted(models.values(), key=used_at):
            if m == replacing or not size(m):
                continue
            token = locks.enter_context(handle(m.folder / ".lock"))
            if not acquire(token, True):
                continue
            victims.append(m)
            shortage -= size(m)
            if shortage <= 0:
                break
        if shortage > 0:
            raise ValueError("可释放的空闲缓存不足，保留运行中模型和系统空间")
        for m in victims:
            log(f"LRU 释放  {m.key} · {size(m) / GIB:.2f} GiB")
            remove(m)


def copy_verified(source, tmp, digest):
    before = stamp(source)
    if before[0] > 64 << 20:
        log(f"复制  {source.name} · {before[0] / GIB:.2f} GiB")
    incoming = hashlib.sha256()
    with source.open("rb") as src, tmp.open("xb") as dst:
        if hasattr(fcntl, "F_NOCACHE"):
            for stream in (src, dst):
                fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
        while buf := src.read(4 << 20):
            if dst.tell() % (256 << 20) == 0:
                if shutil.disk_usage(ROOT).free < RESERVE + before[0] - dst.tell():
                    raise ValueError("复制期间系统盘可用空间不足")
                if dst.tell() and dst.tell() % (2 * GIB) == 0:
                    log(f"已复制  {dst.tell() / GIB:g} / {before[0] / GIB:.2f} GiB")
            if not digest:
                incoming.update(buf)
            dst.write(buf)
        dst.flush()
        os.fsync(dst.fileno())
    digest = digest or incoming.hexdigest()
    sha = hashlib.sha256()
    with tmp.open("rb") as saved:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(saved, fcntl.F_NOCACHE, 1)
        while buf := saved.read(4 << 20):
            sha.update(buf)
    if sha.hexdigest() != digest or before != stamp(source):
        raise ValueError(f"分片已变化或 SHA-256 不匹配  {source.name}")
    tmp.chmod(0o400)
    return [digest, before]


def publish(models, m, policy):
    hashes, old = m.hashes(), record(m)
    names = m.files[1:] if policy == "ple" else m.files
    meta, pending = {}, {}
    for name in m.files:
        src = m.source / name
        if not src.is_file() or not src.stat().st_size or (m.manifest and not hashes.get(name)):
            raise ValueError(f"缺少文件或校验记录  {name}")
        if name in names:
            if valid_file(m, name, old, hashes):
                meta[name] = old[name]
            else:
                pending[name] = m.folder / (name + ".partial")
    # Temporary space is required until every updated file passes verification.
    growth = sum((m.source / n).stat().st_size for n in pending)
    reclaim(models, limit(), growth, m, sum((m.source / n).stat().st_size for n in names))
    marker = m.folder / "verified.partial"
    try:
        for name, tmp in pending.items():
            tmp.parent.mkdir(mode=0o700, exist_ok=True)
            meta[name] = copy_verified(m.source / name, tmp, hashes.get(name))
        for name, tmp in pending.items():
            dest = m.folder / name
            tmp.replace(dest)
            meta[name].append(stamp(dest))
        marker.unlink(missing_ok=True)
        if policy == "ple":
            marker.symlink_to(m.target(False))
            marker.replace(m.target(True))
        with marker.open("x") as out:
            json.dump(meta, out)
        marker.replace(m.folder / "verified.json")
    finally:
        for tmp in (*pending.values(), marker):
            tmp.unlink(missing_ok=True)


def recover(models):
    # Only a writer creates partial files. Recover after SIGKILL on a prior run.
    for item in models.values():
        validate_tree(item)
        if item.folder.exists():
            for path in (*partials(item), item.folder / "verified.partial"):
                path.unlink(missing_ok=True)


def use(m, token, lease):
    os.utime(m.folder / "verified.json", follow_symlinks=False)
    if lease:
        os.set_inheritable(token.fileno(), True)
        _leases.append(token)
    return m.target(True)


def prepare(models, m, policy, lease=False):
    policy = m.policy(policy)
    if policy == "off":
        return m.target(False)
    validate_tree(m)
    # A hit on B can launch while A is being copied.
    if (m.folder / ".lock").is_file():
        token = handle(m.folder / ".lock")
        try:
            if acquire(token, False) and location(m) == policy:
                return use(m, token, lease)
        finally:
            if token not in _leases:
                token.close()
    # All writers take locks in this order. The global lock covers capacity
    # reservations and copying, never the serving lifetime. Waiters recheck.
    with writer():
        recover(models)
        m.folder.mkdir(mode=0o700, exist_ok=True)
        token = handle(m.folder / ".lock")
        try:
            if not acquire(token, False):
                raise ValueError(f"{m.key} 正在更新")
            if location(m) != policy:
                if not acquire(token, True):
                    raise ValueError(f"{m.key} 正在使用，不能更换分片")
                publish(models, m, policy)
                if location(m) != policy or not acquire(token, False):
                    raise ValueError("缓存发布失败")
            return use(m, token, lease)
        finally:
            if token not in _leases:
                token.close()


def select(models, key, dry):
    m = models[key]
    policy = m.policy()
    if policy == "off":
        return m.target(False)
    if dry:
        action = "命中" if location(m) == policy else "启动时准备"
        if all((m.source / n).exists() for n in m.files):
            needed = m.files[1:] if policy == "ple" else m.files
            if sum((m.source / n).stat().st_size for n in needed) > limit():
                log(f"{key} 超出缓存上限，将使用外置原件")
                return m.target(False)
        log(f"预览  {key} · {policy} · {action}，不写盘")
        return m.target(True)
    try:
        path = prepare(models, m, policy, lease=True)
        log(f"内置缓存  {key} · {policy} · 保持外置盘连接")
        return path
    except (OSError, ValueError) as exc:
        log(f"{key} 缓存不可用  {exc}，本次使用外置原件")
        return m.target(False)


def clear(models, key):
    with writer(wait=False), ExitStack() as locks:
        for m in models.values():
            if key not in (m.key, "all"):
                continue
            validate_tree(m)
            if m.folder.is_dir() and not acquire(
                locks.enter_context(handle(m.folder / ".lock")), True
            ):
                raise ValueError(f"{m.key} 正在使用，未清理")
        for m in models.values():
            if key in (m.key, "all"):
                remove(m)
                for tmp in partials(m):
                    tmp.unlink(missing_ok=True)


def resize(models, new_limit):
    with writer(wait=False):
        recover(models)
        reclaim(models, new_limit)
        tmp = ROOT / "limit.partial"
        tmp.unlink(missing_ok=True)
        with tmp.open("x") as out:
            out.write(str(new_limit))
        tmp.replace(ROOT / "limit")


def status(models, verbose=True):
    total = 0
    lines = []
    for m in sorted(models.values(), key=used_at, reverse=True):
        count = size(m)
        total += count
        if not verbose and not count:
            continue
        state = location(m) or ("待校验" if count else "未缓存")
        busy = ""
        if (m.folder / ".lock").is_file():
            with (m.folder / ".lock").open("rb") as token:
                if not acquire(token, True):
                    busy = " · 使用中或准备中"
        when = time.strftime("%m-%d %H:%M", time.localtime(used_at(m) / 1e9)) if used_at(m) else "—"
        lines.append(f"  {m.key:<12} {state:<5} {count / GIB:6.2f} GiB  {when}{busy}")
    print(
        f"内置盘缓存  {total / GIB:.2f} / {limit() / GIB:g} GiB · 系统预留 {RESERVE / GIB:g} GiB"
        f" · 盘可用 {shutil.disk_usage(Path.home()).free / GIB:.1f} GiB"
    )
    if verbose:
        print("  模型         策略    已缓存      最近使用")
        print(*lines, sep="\n")
        print(f"缓存目录  {ROOT}")


HELP = """ai cache [status]                   查看容量和最近使用
ai cache warm [模型] [ple|full]       准备缓存，默认 qwen4-v6
ai cache clear [模型|all]             清除闲置副本，默认 qwen4-v6
ai cache limit GiB                    设置总上限，必要时淘汰闲置副本
ai cache trim                         依当前上限和系统预留淘汰
模型  qwen4-v6、qwen4、qwen3-asr、qwen-image、wan、fasth3
AI_SSD_CACHE=off 可绕过本次缓存。Qwen4 默认 ple，其他模型默认 full。"""


def command(models, args, dry):
    op = args[0] if args else "status"
    params = args[1:]
    if op in ("help", "-h", "--help"):
        print(HELP)
        return
    if op == "status" and not params:
        status(models)
        return
    if op in ("warm", "clear") and len(params) <= (2 if op == "warm" else 1):
        name = params[0] if params else "qwen4-v6"
        key = {
            "performance": "qwen4-v6",
            "vision": "qwen4",
            "text": "qwen4",
            "low": "qwen4",
            "asr": "qwen3-asr",
            "image": "qwen-image",
            "video": "wan",
            "h3": "fasth3",
        }.get(name, name)
        if op == "clear" and (key in models or key == "all"):
            if not dry:
                clear(models, key)
        elif op == "warm" and key in models:
            m = models[key]
            policy = m.policy(params[1] if len(params) == 2 else None)
            if policy == "off":
                raise ValueError("预热需要启用缓存")
            if not dry:
                prepare(models, m, policy)
        else:
            raise ValueError(HELP)
    elif op == "limit" and len(params) == 1 and params[0].isdecimal() and int(params[0]) > 0:
        if not dry:
            resize(models, int(params[0]) * GIB)
    elif op == "trim" and not params:
        if not dry:
            resize(models, limit())
    else:
        raise ValueError(HELP)
    if dry:
        print("预览，不写盘  ai cache", *args)
    status(models)

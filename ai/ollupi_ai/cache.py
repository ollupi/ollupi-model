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
LOCAL_HOME = Path.home() / ".local/share/ollupi-ai"
ROOT = LOCAL_HOME / "models"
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
    # A local manifest can validate the complete group without the source volume.
    local_manifest: bool = False
    aux_source: Path = None

    @property
    def members(self):
        if self.aux_source is None:
            return self.files
        return self.files + (
            "splash-dflash2/config.json",
            "splash-dflash2/model.safetensors",
            "qwen4/mmproj-BF16.gguf",
        )

    def original(self, name):
        return (self.source if name in self.files else self.aux_source) / name

    @property
    def folder(self):
        return ROOT / self.key

    def target(self, cached):
        base = self.folder if cached else self.source
        return base / self.files[0] if self.split else base

    @property
    def local_originals(self):
        return self.source.is_relative_to((LOCAL_HOME / "originals").resolve())

    def policy(self, requested=None):
        value = requested or os.environ.get("AI_SSD_CACHE", "auto").lower()
        if value not in ("auto", "ple", "full", "off"):
            raise ValueError("可选策略 auto、ple、full、off")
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
        # A first dry run reads the volume's manifest without installing it.
        manifest = self.manifest
        if self.local_manifest and not manifest.exists():
            manifest = self.source / "SHA256SUMS"
        return {
            name: digest
            for digest, name in (
                line.split(maxsplit=1)
                for line in manifest.read_text().splitlines()
                if line.strip()
            )
        }


def catalog(models, main, v6, local_manifest=None):
    def gguf(key, first, manifest=None, local=False):
        files = tuple(p.name for p in shards(first))
        return Model(
            key, first.parent, files, split=True, manifest=manifest,
            local_manifest=local, aux_source=models if local else None,
        )

    entries = [
        gguf("qwen4-v6", v6, local_manifest or v6.with_name("SHA256SUMS"), bool(local_manifest)),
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
        or any((m.folder / p).parent.is_symlink() for p in m.members)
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
    if (
        not isinstance(entry, list)
        or len(entry) != 3
        or not isinstance(entry[1], list)
        or len(entry[1]) != 4
        or path.is_symlink()
        or not path.is_file()
    ):
        return False
    return (
        (not m.manifest or name not in m.files or (name in hashes and hashes[name] == entry[0]))
        and (m.local_manifest or entry[1] == stamp(m.original(name)))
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
        for name in m.members:
            path = m.folder / name
            if m.split and name == m.files[0] and path.is_symlink():
                if not path.samefile(m.original(name)):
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
        for name in m.members
        if not (m.folder / name).is_symlink() and (m.folder / name).is_file()
    )


def used_at(m):
    try:
        return (m.folder / "verified.json").lstat().st_mtime_ns
    except FileNotFoundError:
        return 0


def remove(m):
    validate_tree(m)
    for name in (*m.members, "verified.json", "verified.partial"):
        (m.folder / name).unlink(missing_ok=True)


def partials(m):
    for name in m.members:
        yield m.folder / (name + ".partial")


class NoRoom(ValueError):
    """A smaller policy can be tried before any eviction or copying."""


def reclaim(models, maximum, requested=0, replacing=None, final_size=0, dry=False):
    """Under the writer lock. Plan first so an impossible fit evicts nothing."""
    if final_size > maximum:
        raise NoRoom(f"需要 {final_size / GIB:.2f} GiB，超过缓存上限 {maximum / GIB:g} GiB")
    total = sum(size(m) for m in models.values())
    # The cap is on committed models. Also reserve physical room for verified
    # replacements while the previous version still exists.
    net = final_size - (size(replacing) if replacing else 0)
    volume = ROOT if ROOT.exists() else Path.home()
    shortage = max(total + net - maximum, RESERVE + requested - shutil.disk_usage(volume).free)
    if shortage <= 0:
        return
    victims = []
    with ExitStack() as locks:
        for m in sorted(models.values(), key=used_at):
            if m == replacing or not size(m):
                continue
            lock = m.folder / ".lock"
            if not dry or lock.is_file():
                token = locks.enter_context(lock.open("rb") if dry else handle(lock))
                if not acquire(token, True):
                    continue
            victims.append(m)
            shortage -= size(m)
            if shortage <= 0:
                break
        if shortage > 0:
            raise NoRoom("可释放的空闲缓存不足，保留运行中模型和系统空间")
        for m in victims:
            action = "预计释放" if dry else "释放"
            log(f"LRU {action}  {m.key} · {size(m) / GIB:.2f} GiB")
            if not dry:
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


def require_originals(m):
    for name in m.members:
        src = m.original(name)
        if not src.is_file() or not src.stat().st_size or not os.access(src, os.R_OK):
            raise ValueError(f"外置原件不可用  {src}，请连接模型盘。")


def plan(models, m, policy, dry=False):
    """Reserve only after a complete policy fits. A preview never creates locks."""
    require_originals(m)
    hashes, old = m.hashes(), record(m)
    if m.manifest and not all(hashes.get(name) for name in m.files):
        raise ValueError(f"{m.key} 缺少校验记录")
    choices = (policy,)
    if policy == "auto":
        choices = ("full", "ple") if m.split else ("full",)
    for choice in choices:
        names = m.members[1:] if choice == "ple" else m.members
        meta = {n: old[n] for n in names if valid_file(m, n, old, hashes)}
        pending = {n: m.folder / (n + ".partial") for n in names if n not in meta}
        growth = sum(m.original(n).stat().st_size for n in pending)
        final = growth + sum(entry[2][0] for entry in meta.values())
        if not pending and location(m) == choice:
            return choice, meta, pending, hashes
        try:
            reclaim(models, limit(), growth, m, final, dry=dry)
        except NoRoom:
            if choice == choices[-1]:
                raise
            continue
        return choice, meta, pending, hashes


def publish(models, m, policy):
    policy, meta, pending, hashes = plan(models, m, policy)
    if not pending and location(m) == policy:
        return policy
    marker = m.folder / "verified.partial"
    try:
        for name, tmp in pending.items():
            tmp.parent.mkdir(mode=0o700, exist_ok=True)
            meta[name] = copy_verified(m.original(name), tmp, hashes.get(name))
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
        return policy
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


def hit(policy, current):
    return current == policy or (policy == "auto" and current == "full")


def prepare(models, m, policy, lease=False):
    policy = m.policy(policy)
    if policy == "off":
        return m.target(False)
    validate_tree(m)
    # A hit on B can launch while A is being copied.
    if (m.folder / ".lock").is_file():
        token = handle(m.folder / ".lock")
        try:
            if acquire(token, False) and hit(policy, location(m)):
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
            current = location(m)
            if not hit(policy, current):
                if not acquire(token, True):
                    if policy == "auto" and current == "ple" and acquire(token, False):
                        return use(m, token, lease)
                    raise ValueError(f"{m.key} 正在使用，不能更换分片")
                policy = publish(models, m, policy)
                if location(m) != policy or not acquire(token, False):
                    raise ValueError("缓存发布失败")
            return use(m, token, lease)
        finally:
            if token not in _leases:
                token.close()


def select(models, key, dry):
    m = models[key]
    policy = m.policy()
    if policy == "auto" and m.local_originals:
        require_originals(m)
        log(f"本机原件  {key} · 直接读取，不重复缓存")
        return m.target(False)
    if policy == "off":
        require_originals(m)
        return m.target(False)
    try:
        if dry:
            current = location(m)
            match = hit(policy, current)
            chosen = current if match else plan(models, m, policy, dry=True)[0]
            action = "命中" if match or chosen == current else "启动时准备"
            log(f"预览  {key} · {policy} → {chosen} · {action}，不写盘")
            return m.target(True)
        path = prepare(models, m, policy, lease=True)
        chosen = location(m)
        hint = "可离线运行" if m.local_manifest and chosen == "full" else "保持外置盘连接"
        log(f"内置缓存  {key} · {policy} → {chosen} · {hint}")
        return path
    except (OSError, ValueError) as exc:
        require_originals(m)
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
        if m.local_originals and not count and all(m.original(n).is_file() for n in m.members):
            state = "本机原件"
        busy = ""
        if (m.folder / ".lock").is_file():
            with (m.folder / ".lock").open("rb") as token:
                if not acquire(token, True):
                    busy += " · 使用中或准备中"
        when = time.strftime("%m-%d %H:%M", time.localtime(used_at(m) / 1e9)) if used_at(m) else "—"
        lines.append(f"  {m.key:<12} {state:<5} {count / GIB:6.2f} GiB  {when}{busy}")
    print(
        f"内置盘缓存  {total / GIB:.2f} / {limit() / GIB:g} GiB · 系统预留 {RESERVE / GIB:g} GiB"
        f" · 盘可用 {shutil.disk_usage(Path.home()).free / GIB:.1f} GiB"
    )
    if verbose:
        print(f"默认策略  {os.getenv('AI_SSD_CACHE', 'auto')} · LRU 淘汰闲置权重")
        print("  模型         策略    已缓存      最近使用")
        print(*lines, sep="\n")
        print(f"缓存目录  {ROOT}")


HELP = """ai cache [status]                   查看容量和最近使用
ai cache warm [模型] [auto|ple|full]       准备缓存，默认 qwen4-v6
ai cache clear [模型|all]             清除闲置副本，默认 qwen4-v6
ai cache limit GiB                    设置总上限，必要时淘汰闲置副本
ai cache trim                         依当前上限和系统预留淘汰
模型  qwen4-v6、qwen4、qwen3-asr、qwen-image、wan、fasth3
默认 auto 优先完整缓存，Qwen4 空间不足时尝试 ple，仍放不下则使用原件。AI_SSD_CACHE=off 可绕过缓存。"""


def command(models, args, dry, *, prepare_v6=None):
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
            "turbo": "qwen4-v6",
            "stable": "qwen4-v6",
            "saver": "qwen4-v6",
            "vision": "qwen4",
            "text": "qwen4",
            "low": "qwen4",
            "balanced": "qwen4",
            "eco": "qwen4",
            "auto": "qwen4",
            "dual": "qwen4",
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
            if key == "qwen4-v6" and prepare_v6:
                prepare_v6(dry)
            if policy == "auto" and m.local_originals:
                require_originals(m)
                log(f"本机原件  {key} · 无需预热")
            elif dry:
                current = location(m)
                chosen = current if hit(policy, current) else plan(models, m, policy, dry=True)[0]
                log(f"预览  {key} · {policy} → {chosen}，不写盘")
            else:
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

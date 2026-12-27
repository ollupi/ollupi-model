import hashlib
import os
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ollupi_ai import cache as ssd


class CacheTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.first = self.base / "q-00001-of-00002.gguf"
        self.second = ssd.shards(self.first)[1]
        self.first.write_bytes(b"main")
        self.second.write_bytes(b"ple")
        self.manifest = self.base / "SHA256SUMS"
        self.update_manifest()
        self.m = ssd.Model(
            "v6", self.base, (self.first.name, self.second.name), True, self.manifest
        )
        self.models = {"v6": self.m}
        for key in ("a", "b", "c"):
            (self.base / key).write_bytes(key.encode() * 4)
            self.models[key] = ssd.Model(key, self.base, (key,))
        for key, value in (("ROOT", self.base / "cache"), ("RESERVE", 0), ("DEFAULT_LIMIT", 100)):
            p = patch.object(ssd, key, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.release)

    def release(self):
        while ssd._leases:
            ssd._leases.pop().close()

    def update_manifest(self):
        self.manifest.write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                for p in ssd.shards(self.first)
            )
        )

    def warm(self, key, policy="full", lease=False):
        return ssd.prepare(self.models, self.models[key], policy, lease)

    def test_reuse_and_full(self):
        target = self.warm("v6", "ple")
        self.assertTrue(target.samefile(self.first))
        ple = target.with_name(self.second.name)
        self.assertFalse(ple.samefile(self.second))
        with patch.object(ssd, "copy_verified", side_effect=AssertionError):
            self.assertEqual(target, self.warm("v6", "ple"))
        original = ssd.stamp(ple)
        self.warm("v6")
        self.assertFalse(target.is_symlink())
        self.assertEqual(target.read_bytes(), b"main")
        self.assertEqual(ssd.stamp(ple), original)
        self.warm("v6", "ple")
        self.assertTrue(target.is_symlink())

    def test_local_manifest_allows_offline_hits_but_not_pinning(self):
        local = self.models["v6"] = replace(self.m, local_manifest=True)
        target = self.warm("v6", "auto")
        self.first.unlink()
        self.second.unlink()
        self.assertEqual(ssd.location(local), "full")
        with patch.dict(os.environ, AI_SSD_CACHE="auto"):
            self.assertEqual(ssd.select(self.models, "v6", False), target)
        self.release()
        os.utime(local.folder / "verified.json", (1, 1))
        self.warm("a")
        ssd.resize(self.models, 7)
        self.assertEqual(ssd.size(local), 0)
        self.assertEqual(ssd.location(self.models["a"]), "full")
        with self.assertRaisesRegex(ValueError, "连接模型盘"):
            ssd.select(self.models, "v6", False)

    def test_auto_lru_full_ple_and_upgrade(self):
        ssd.resize(self.models, 8)
        self.warm("a", lease=True)
        self.warm("b")
        target = self.warm("v6", "auto")
        self.assertTrue(target.samefile(self.first))
        self.assertEqual(ssd.location(self.m), "ple")
        self.assertEqual(ssd.size(self.models["a"]), 4)
        self.assertEqual(ssd.size(self.models["b"]), 0)
        self.release()
        ple_stamp = ssd.stamp(self.m.folder / self.second.name)
        self.warm("v6", "auto")
        self.assertEqual(ssd.location(self.m), "full")
        self.assertEqual(ssd.stamp(self.m.folder / self.second.name), ple_stamp)
        self.assertEqual(ssd.size(self.models["a"]), 0)

    def test_auto_no_fit_does_not_evict_or_bypass_busy_lease(self):
        ssd.resize(self.models, 8)
        self.warm("v6", lease=True)
        with patch.dict(os.environ, AI_SSD_CACHE="auto"):
            self.assertEqual(ssd.select(self.models, "a", False), self.base)
            self.assertEqual(ssd.location(self.m), "full")
            self.release()
            (self.base / "a").write_bytes(b"x" * 9)
            self.assertEqual(ssd.select(self.models, "a", False), self.base)
            self.assertEqual(ssd.location(self.m), "full")
            (self.base / "a").write_bytes(b"a" * 4)
            self.assertEqual(ssd.select(self.models, "a", True), self.models["a"].folder)
            self.assertEqual(ssd.location(self.m), "full")
            self.assertEqual(ssd.size(self.models["a"]), 0)
            self.assertEqual(ssd.select(self.models, "a", False), self.models["a"].folder)
            self.assertEqual(ssd.size(self.m), 0)

    def test_auto_disk_reserve_fallbacks(self):
        with patch.dict(os.environ, AI_SSD_CACHE="auto"), patch.object(
            ssd.shutil, "disk_usage", return_value=SimpleNamespace(free=2)
        ):
            self.assertEqual(ssd.select(self.models, "v6", False), self.first)
            self.assertEqual(ssd.size(self.m), 0)
        with patch.object(ssd.shutil, "disk_usage", return_value=SimpleNamespace(free=3)):
            self.warm("v6", "auto")
        self.assertEqual(ssd.location(self.m), "ple")

    def test_bad_sha_and_update(self):
        self.warm("v6", "ple")
        self.second.write_bytes(b"new")
        self.assertIsNone(ssd.location(self.m))
        with self.assertRaises(ValueError):
            self.warm("v6", "ple")
        ple = self.m.folder / self.second.name
        self.assertEqual(ple.read_bytes(), b"ple")
        self.assertFalse(list(self.m.folder.glob("*.partial")))
        self.update_manifest()
        self.warm("v6", "ple")
        self.assertEqual(ple.read_bytes(), b"new")
        ple.chmod(0o600)
        ple.write_bytes(b"bad")
        self.assertIsNone(ssd.location(self.m))

    def test_space_dry_off(self):
        with patch.dict(os.environ, AI_SSD_CACHE="ple"):
            ssd.select(self.models, "v6", True)
            self.assertFalse(ssd.ROOT.exists())
            with patch.object(ssd, "RESERVE", 1 << 60):
                self.assertEqual(ssd.select(self.models, "v6", False), self.first)
        with patch.dict(os.environ, AI_SSD_CACHE="off"):
            self.assertEqual(ssd.select(self.models, "v6", False), self.first)

    def test_busy_and_clear(self):
        self.warm("a")
        self.warm("v6", "ple", True)
        with self.assertRaises(ValueError):
            ssd.clear(self.models, "all")
        self.assertEqual(ssd.location(self.models["a"]), "full")
        self.release()
        ssd.clear(self.models, "v6")
        self.assertEqual(self.first.read_bytes(), b"main")
        self.assertEqual(self.second.read_bytes(), b"ple")
        self.assertFalse(self.m.target(True).exists())

    def test_lru_refresh(self):
        ssd.resize(self.models, 8)
        for k in ("a", "b", "a", "c"):
            self.warm(k)
            time.sleep(0.002)
        self.assertEqual([ssd.size(self.models[k]) for k in "abc"], [4, 0, 4])
        self.assertTrue((self.base / "b").exists())
        ssd.resize(self.models, 4)
        self.assertEqual(ssd.size(self.models["a"]), 0)

    def test_skip_active_and_refuse_impossible(self):
        ssd.resize(self.models, 8)
        self.warm("a", lease=True)
        self.warm("b")
        with self.assertRaises(ValueError):
            self.warm("v6")
        self.assertEqual(ssd.size(self.models["b"]), 4)
        self.warm("c")
        self.assertEqual([ssd.size(self.models[k]) for k in "abc"], [4, 0, 4])
        with self.assertRaises(ValueError):
            ssd.resize(self.models, 3)
        self.assertEqual(ssd.limit(), 8)
        self.assertEqual(ssd.size(self.models["c"]), 4)

    def test_no_manifest_update_and_orphan(self):
        ssd.resize(self.models, 4)
        folder = self.warm("a")
        (folder / "a.partial").write_bytes(b"interrupted")
        (self.base / "a").write_bytes(b"abcd")
        self.warm("a")
        self.assertEqual((folder / "a").read_bytes(), b"abcd")
        self.assertFalse((folder / "a.partial").exists())

    def test_dry_run_management(self):
        for args in (["clear", "all"], ["warm", "a"], ["limit", "2"], ["trim"]):
            ssd.command(self.models, args, True)
        self.assertFalse(ssd.ROOT.exists())

    def test_disk_reserve_reclaims_only_what_is_needed(self):
        a = self.warm("a")
        self.warm("b")
        os.utime(a / "verified.json", (1, 1))

        def disk(_):
            free = 26 if (a / "a").exists() else 30
            return SimpleNamespace(free=free)

        with patch.object(ssd, "RESERVE", 25), patch.object(ssd.shutil, "disk_usage", disk):
            self.warm("c")
        self.assertEqual([ssd.size(self.models[k]) for k in "abc"], [0, 4, 4])

    def test_hit_bypasses_unrelated_writer(self):
        self.warm("a")
        with ssd.writer(), patch.object(ssd, "writer", side_effect=AssertionError):
            self.assertEqual(self.warm("a"), self.models["a"].folder)

    def test_invalid_key_cannot_select_files(self):
        for args in (["clear", ".."], ["warm", "/tmp"], ["limit", "-1"]):
            with self.assertRaises(ValueError):
                ssd.command(self.models, args, False)

    def test_symlink_parent_protection(self):
        ssd.ROOT.mkdir()
        self.m.folder.symlink_to(self.base)
        with self.assertRaises(ValueError):
            ssd.clear(self.models, "v6")
        self.assertTrue(self.first.exists())

    def child(self, code):
        return subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-c",
                """
import os, sys, time
from pathlib import Path
from ollupi_ai import cache as c
root = Path(sys.argv[1])
c.ROOT = root / 'cache'
c.RESERVE = 0
m = c.Model('a',root,('a',))
"""
                + code,
                str(self.base),
            ],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            text=True,
        )

    def test_coalesce_across_processes(self):
        workers = [
            self.child("""
copy = c.copy_verified
def counted(*args):
    with (root / 'count').open('a') as f:
        f.write('x')
    time.sleep(.25)
    return copy(*args)
c.copy_verified = counted
print((c.prepare({'a':m}, m, 'full') / 'a').read_text())
""")
            for _ in range(4)
        ]
        for w in workers:
            self.assertEqual(w.communicate(timeout=10)[0].strip(), "aaaa")
            self.assertEqual(w.returncode, 0)
        self.assertEqual((self.base / "count").read_text(), "x")

    def test_lease_through_exec(self):
        w = self.child("""
c.prepare({'a':m}, m, 'full', lease=True)
os.execl('/bin/bash', 'bash', '-c', 'echo ready; exec /bin/sleep 10')
""")
        try:
            self.assertEqual(w.stdout.readline().strip(), "ready")
            with self.assertRaises(ValueError):
                ssd.clear(self.models, "a")
        finally:
            w.terminate()
            w.communicate(timeout=5)
        ssd.clear(self.models, "a")


if __name__ == "__main__":
    unittest.main()

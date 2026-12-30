"""No model, SSD or running server required."""

import hashlib
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ollupi_ai import cli, launch, monitor, settings


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name).resolve()
        self.root = self.home / "model volume"
        self.env = {
            **os.environ,
            "HOME": str(self.home),
            "AI_HOME": str(self.root),
            "PORT": "9931",
        }
        self.env.pop("AI_SSD_CACHE", None)
        self.env.pop("SPLASH_BIN", None)
        self.env.pop("SPLASH_REASONING_EFFORT", None)
        self.env.pop("AI_PERFORMANCE_HOME", None)
        self.env.pop("SPLASH_DEFAULT_REASONING_EFFORT", None)
        self.env.pop("SPLASH_THINKING_TOKEN_BUDGET", None)

    def invoke(self, *args, code=0):
        # The fake model files are a few bytes. Exercise the CLI even on
        # machines below the production reserve. test_cache covers low space.
        entry = (
            "import runpy; from ollupi_ai import cache; cache.RESERVE = 0; "
            "runpy.run_module('ollupi_ai', run_name='__main__', alter_sys=True)"
        )
        p = subprocess.run(
            [sys.executable, "-B", "-c", entry, *args],
            cwd=Path(__file__).resolve().parents[1],
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, code, p.stdout + p.stderr)
        return p

    def fake(self, path):
        dest = self.root / path.relative_to(settings.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")
        dest.chmod(0o700)
        return dest

    def test_help_without_model_volume(self):
        self.assertIn("qwen4 performance", self.invoke("--help").stdout)
        self.assertIn("warm", self.invoke("cache", "help").stdout)
        self.assertIn("AI_HOME", self.invoke("qwen4", code=1).stderr)
        self.assertFalse(self.root.exists())

    def test_retired_adapter_modes(self):
        self.assertNotIn("lora", self.invoke("list").stdout.lower())
        self.assertNotIn("lora", settings.KEYS)
        for args in (
            ["qwen4-lora"],
            ["qwen4-lora", "performance"],
            ["qwen4-lora", "balanced"],
            ["qwen4", "lora"],
            ["lora"],
            ["lora-performance"],
            ["lora-balanced"],
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "ai list"):
                cli.resolve(args)

    def test_aliases_and_validation(self):
        self.assertEqual(cli.resolve(["qwen4"]), ("vision", []))
        self.assertEqual(cli.resolve(["qwen4", "performance", "64K"]), ("performance", ["64K"]))
        self.assertEqual(cli.resolve(["qwen3-asr", "swift"]), ("swift", []))
        self.assertEqual(cli.resolve(["wan", "a b"]), ("video", ["a b"]))
        with self.assertRaises(ValueError):
            cli.resolve(["qwen3-asr", "transcribe"])

    def test_standard_profiles_without_legacy_splash(self):
        for name in settings.CACHE["qwen4"].files:
            self.fake(settings.MAIN.parent / name)
        for path in (
            settings.VISION,
            settings.DRAFT / "config.json",
            settings.DRAFT / "model.safetensors",
        ):
            self.fake(path)
        runtime = settings.MAIN_RUNTIME
        python = self.fake(runtime / "python/bin/python3")
        launcher = self.fake(runtime / "install/launcher.py")
        self.fake(runtime / "engine/splash")

        def preview(mode, *args):
            out = self.invoke("--dry-run", "qwen4", mode, *args).stdout
            cmd = shlex.split(out.splitlines()[-1])
            self.assertTrue(cmd[0].startswith("AI_HOME="))
            self.assertEqual(cmd[1:3], [
                "SPLASH_DEFAULT_REASONING_EFFORT=high",
                "SPLASH_THINKING_TOKEN_BUDGET=4096",
            ])
            return cmd[3:]

        for mode, ctx, budget in (
            ("balanced", "128K", "18G"),
            ("eco", "64K", "16G"),
            ("auto", "128K", None),
        ):
            with self.subTest(mode=mode):
                cmd = preview(mode)
                self.assertEqual(
                    cmd[:5], [str(python.resolve()), "-s", "-u", str(launcher.resolve()), "serve"]
                )
                self.assertEqual(cmd[cmd.index("--max-context") + 1], ctx)
                self.assertEqual("--mmproj" in cmd, mode == "balanced")
                self.assertEqual("--language-only" in cmd, mode != "balanced")
                if budget:
                    self.assertEqual(cmd[cmd.index("--max-memory") + 1], budget)
                else:
                    self.assertNotIn("--max-memory", cmd)

        legacy = self.home / ".local/bin/splash"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("#!/bin/sh\n")
        legacy.chmod(0o700)
        self.assertEqual(preview("balanced")[0], str(legacy))
        self.env["SPLASH_BIN"] = sys.executable
        self.assertEqual(preview("balanced")[0], sys.executable)

    def test_performance_preview_is_offline_and_read_only(self):
        runtime = settings.ROOT / "runtime" / settings.V6_RUNTIME.name
        for src in settings.CACHE["qwen4-v6"].files:
            self.fake(settings.V6.parent / src)
        for src in (
            settings.VISION,
            settings.DRAFT / "config.json",
            settings.DRAFT / "model.safetensors",
            runtime / "install/launcher.py",
            runtime / "engine/splash",
            runtime / "python/bin/python3",
        ):
            self.fake(src)
        sha = self.fake(settings.V6.with_name("SHA256SUMS"))
        sha.write_text("".join(f"{'a'*64}  {n}\n" for n in settings.CACHE["qwen4-v6"].files))
        self.invoke("--dry-run", "qwen4", "performance", "0K", code=1)
        args = shlex.split(
            self.invoke("--dry-run", "qwen4", "performance", "64K").stdout.splitlines()[-1]
        )
        self.assertIn("--offline", args)
        self.assertEqual(args[args.index("--max-memory") + 1], "20G")
        self.assertNotIn("--lora", args)
        self.assertEqual(args[args.index("--max-context") + 1], "64K")
        self.assertEqual(
            args[args.index("--model-dir") + 1],
            str(self.home / ".local/share/ollupi-ai/models/qwen4-v6" / settings.V6.name),
        )
        self.env["AI_SSD_CACHE"] = "off"
        off = self.invoke("--dry-run", "qwen4", "performance")
        self.assertIn(str(self.root / "models/qwen4-atomic-v6"), off.stdout)
        self.assertFalse((self.home / "Library/Caches").exists())
        self.assertFalse((self.home / ".local/share/ollupi-ai/models").exists())

    def default_v6_volume(self, version="1.9.2"):
        rt = settings.ROOT / f"runtime/splash-{version}-arm64-macos26"
        for src in (
            rt / "install/launcher.py",
            rt / "engine/splash",
            settings.VISION,
            settings.DRAFT / "config.json",
            settings.DRAFT / "model.safetensors",
        ):
            self.fake(src)
        python = self.fake(rt / "python/bin/python3.13")
        python.write_text('#!/bin/sh\nprintf "fixture %s\\n" "$@"\n')
        python.with_name("python3").symlink_to(python.name)
        names = settings.CACHE["qwen4-v6"].files
        for name in names:
            self.fake(settings.V6.parent / name)
        digest = hashlib.sha256(b"x").hexdigest()
        self.fake(settings.V6.with_name("SHA256SUMS")).write_text(
            "".join(f"{digest}  {n}\n" for n in names)
        )
        return self.root / "runtime" / rt.name

    def test_init_and_first_warm_default_layout(self):
        runtime = self.default_v6_volume()
        del self.env["AI_HOME"]
        base = self.home / ".local/share/ollupi-ai"
        self.invoke("--dry-run", "init", str(self.root))
        self.assertFalse(base.exists())
        self.invoke("init", str(self.root))
        self.assertIn(str(self.root.resolve()), self.invoke("list").stdout)
        for name in ("models", "runtime", "cache", "config", "logs", "learning", "benchmarks"):
            self.assertTrue((base / name).is_dir())
        self.invoke("--dry-run", "cache", "warm", "stable")
        self.assertEqual(list((base / "runtime").iterdir()), [])
        self.invoke("cache", "warm", "stable")
        local = base / "runtime" / runtime.name
        self.assertTrue((local / "python/bin/python3").is_symlink())
        self.root.rename(self.home / "offline")
        self.assertIn("full", self.invoke("cache").stdout)
        for key in ("performance", "stable", "saver", "turbo"):
            output = self.invoke("--dry-run", "qwen4", key).stdout
            self.assertIn(str(local.resolve()), output)
            self.assertIn("--persistent-cache", output)
            self.assertNotIn(str(self.root), output)
        self.env["AI_HOME"] = str(self.home / "override")
        self.assertIn(str((self.home / "override").resolve()), self.invoke("list").stdout)

    def test_first_launch_without_init_or_warm(self):
        runtime = self.default_v6_volume("1.9.1")
        self.env.pop("AI_HOME")
        self.root.rename(self.home / "AI-Models")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = self.env["PORT"] = str(sock.getsockname()[1])
        base = self.home / ".local/share/ollupi-ai"
        self.assertIn("1.9.1", self.invoke("--dry-run", "qwen4", "saver").stdout)
        self.assertFalse(base.exists())
        self.assertIn("fixture --persistent-cache", self.invoke("qwen4", "saver").stdout)
        self.assertTrue((base / "runtime" / runtime.name / "engine/splash").exists())
        self.assertTrue((base / f"cache/splash-kv/v6-{port}").is_dir())
        (self.home / "AI-Models").rename(self.home / "offline")
        self.assertIn("fixture --draft-model", self.invoke("qwen4", "stable").stdout)

    def test_init_rejects_cache_as_source(self):
        base = self.home / ".local/share/ollupi-ai"
        self.invoke("init", str(base), code=1)
        self.assertFalse(base.exists())

    def test_failed_install_does_not_publish_runtime(self):
        runtime = self.default_v6_volume()
        (runtime / "foreign").symlink_to(self.root / "models")
        self.invoke("cache", "warm", code=1)
        base = self.home / ".local/share/ollupi-ai"
        self.assertFalse((base / "runtime" / runtime.name).exists())
        self.assertFalse((base / "models/qwen4-v6").exists())
        (runtime / "foreign").unlink()
        self.invoke("cache", "warm")

    def test_local_v6_tiers_without_source_volume(self):
        local = self.home / "local install"
        self.env["AI_PERFORMANCE_HOME"] = str(local)
        runtime = local / "runtime" / settings.V6_RUNTIME.name
        for path in (
            runtime / "install/launcher.py",
            runtime / "engine/splash",
            runtime / "python/bin/python3",
            self.root / "models/qwen4/mmproj-BF16.gguf",
            self.root / "models/splash-dflash2/config.json",
            self.root / "models/splash-dflash2/model.safetensors",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
            path.chmod(0o700)
        manifest = local / settings.V6.relative_to(settings.ROOT).with_name("SHA256SUMS")
        manifest.parent.mkdir(parents=True)
        names = settings.CACHE["qwen4-v6"].files
        for name in names:
            self.fake(settings.V6.parent / name)
        digest = hashlib.sha256(b"x").hexdigest()
        manifest.write_text("".join(f"{digest}  {name}\n" for name in names))
        self.invoke("cache", "warm", "performance")
        self.env["AI_SSD_CACHE"] = "off"
        off = self.invoke("--dry-run", "qwen4", "stable")
        self.assertIn(str(self.root.resolve() / "models/qwen4-atomic-v6"), off.stdout)
        self.assertIn(str(self.root.resolve() / "models/splash-dflash2"), off.stdout)
        self.env.pop("AI_SSD_CACHE")
        self.root.rename(self.home / "unmounted")
        self.assertIn("full", self.invoke("cache").stdout)
        for key, limit in (("turbo", 22), ("performance", 20), ("stable", 18), ("saver", 16)):
            with self.subTest(key=key):
                preview = self.invoke("--dry-run", "qwen4", key)
                self.assertNotIn(str(self.root), preview.stdout)
                args = shlex.split(preview.stdout.splitlines()[-1])
                self.assertIn("SPLASH_DEFAULT_REASONING_EFFORT=high", args)
                self.assertIn("SPLASH_THINKING_TOKEN_BUDGET=4096", args)
                self.assertNotIn("--reasoning-effort", args)
                self.assertNotIn("--sampling-default", args)
                self.assertIn(str(runtime.resolve() / "python/bin/python3"), args)
                self.assertIn("--persistent-cache", args)
                self.assertEqual(
                    args[args.index("--cache-dir") + 1],
                    str(self.home / ".local/share/ollupi-ai/cache/splash-kv/v6-9931"),
                )
                self.assertIn("--mmproj", args)
                self.assertEqual(args[args.index("--max-cache-disk") + 1], "8G")
                self.assertEqual(args[args.index("--max-memory") + 1], f"{limit}G")
                self.assertEqual(args[args.index("--max-context") + 1], "128K")
                self.assertEqual(args[args.index("--idle-release") + 1], "120s")
                self.assertFalse(Path(args[args.index("--model-dir") + 1]).is_symlink())
        self.invoke("cache", "warm", "stable")
        self.invoke("cache", "warm", "saver", "ple", code=1)
        self.invoke("cache", "clear", "saver")
        self.assertFalse((self.home / ".local/share/ollupi-ai/models/qwen4-v6/qwen4/mmproj-BF16.gguf").exists())
        self.assertIn("连接模型盘", self.invoke("--dry-run", "qwen4", "stable", code=1).stderr)
        self.assertFalse(self.root.exists())

    def test_bundled_adapters(self):
        for key in ("qwen3-asr", "qwen-image"):
            item = settings.CACHE[key]
            for name in item.files:
                self.fake(item.source / name)
        self.fake(settings.ROOT / "runtime/omni/server/qwen3_asr_server")
        self.fake(settings.ROOT / "bin/draw-things-cli")
        self.assertIn("adapters/omni-asr.sh", self.invoke("--dry-run", "qwen3-asr").stdout)
        preview = self.invoke("--dry-run", "qwen-image", "a b; $x")
        self.assertEqual(shlex.split(preview.stdout.splitlines()[-1])[-1], "a b; $x")
        for path in settings.ADAPTERS.glob("*.sh"):
            subprocess.run(["/bin/bash", "-n", str(path)], check=True)

    def test_busy_port_precedes_cache(self):
        with (
            patch.object(launch, "chat_command", return_value=[sys.executable]),
            patch.object(launch, "check_port", return_value="123"),
            patch.object(launch, "running_performance", return_value=False),
            patch.object(launch, "cached_command") as select,
        ):
            with self.assertRaises(ValueError):
                launch.launch("performance", [], False)
            select.assert_not_called()


class MonitorTests(unittest.TestCase):
    def test_metal_budget(self):
        data = {
            "metrics": {},
            "memory_actual": {"allocated_bytes": 17 << 30},
            "memory_plan": {"budget": {"hard_budget_bytes": 20 << 30}},
            "disk": {"persistent": True, "limit_bytes": 8 << 30, "kv_bytes": 4 << 20},
            "cache": {"kv_disk_hit_tokens": 384},
        }
        rendered = monitor.render((1, 1, data), None, None)
        self.assertIn("17.00 GiB · 上限 20 GiB", rendered)
        self.assertIn("SSD 持久缓存  KV 4.00 MiB · 本次运行从盘恢复 384 tokens", rendered)

    def test_rate_and_restart(self):
        def sample(t, identity, tokens):
            return t, identity, {"metrics": {"decode_output_tokens": tokens}}

        a = sample(1, 7, 10)
        self.assertEqual(monitor.rate(a, sample(3, 7, 50)), 20)
        for b in (sample(1, 7, 25), sample(2, 8, 30), sample(2, 7, 3)):
            self.assertIsNone(monitor.rate(a, b))

    def test_no_request_text_in_monitor(self):
        data = {
            "metrics": {"decode_output_tokens": 10},
            "active_requests": [
                {
                    "phase": "decode",
                    "id": 1,
                    "prompt_processed": 2,
                    "prompt_tokens": 2,
                    "generated_tokens": 10,
                    "prompt": "private input",
                }
            ],
        }
        self.assertNotIn("private input", monitor.render((1, 1, data), None, None))

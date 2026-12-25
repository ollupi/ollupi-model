"""No model, SSD or running server required."""

import os
import shlex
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
        self.home = Path(directory.name)
        self.root = self.home / "model volume"
        self.env = {
            **os.environ,
            "HOME": str(self.home),
            "AI_HOME": str(self.root),
            "AI_SSD_CACHE": "ple",
            "PORT": "9931",
        }

    def invoke(self, *args, code=0):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "ollupi_ai", *args],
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

    def test_performance_preview_is_offline_and_read_only(self):
        runtime = settings.V6_RUNTIME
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
        self.invoke("--dry-run", "qwen4", "performance", "0K", code=1)
        args = shlex.split(
            self.invoke("--dry-run", "qwen4", "performance", "64K").stdout.splitlines()[-1]
        )
        self.assertIn("--offline", args)
        self.assertNotIn("--lora", args)
        self.assertEqual(args[args.index("--max-context") + 1], "64K")
        self.assertEqual(
            args[args.index("--model-dir") + 1],
            str(self.home / "Library/Caches/ollupi-ai/qwen4-v6" / settings.V6.name),
        )
        self.env["AI_SSD_CACHE"] = "off"
        off = self.invoke("--dry-run", "qwen4", "performance")
        self.assertIn(str(self.root / "models/qwen4-atomic-v6"), off.stdout)
        self.assertFalse((self.home / "Library/Caches").exists())

    def test_bundled_adapters(self):
        self.fake(settings.SPEECH)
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

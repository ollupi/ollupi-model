"""Installer tests use only synthetic payloads and disposable home directories."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ollupi_ai import download as dl


class DownloadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.asset = dl.Asset(Path("file"), dl.HF + "/file", 3, hashlib.sha256(b"abc").hexdigest())
        self.path = self.home / "file"

    def test_resume_verify_and_reuse(self):
        tmp = dl.partial(self.path)
        tmp.write_bytes(b"ab")

        def resume(cmd):
            self.assertIn("--continue-at", cmd)
            self.assertEqual(cmd[cmd.index("--output") + 1], str(tmp))
            with tmp.open("ab") as stream:
                stream.write(b"c")
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(dl.subprocess, "run", side_effect=resume) as curl:
            dl.fetch(self.home, self.asset)
            dl.fetch(self.home, self.asset)
            self.assertEqual(curl.call_count, 1)
        self.assertFalse(tmp.exists())
        self.assertEqual(self.path.read_bytes(), b"abc")

    def test_corrupt_file_is_never_published_or_overwritten(self):
        tmp = dl.partial(self.path)
        tmp.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            dl.fetch(self.home, self.asset)
        self.assertFalse(tmp.exists())
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "已保留"):
            dl.fetch(self.home, self.asset)
        self.assertEqual(self.path.read_bytes(), b"bad")

    def test_failure_keeps_interrupted_download(self):
        tmp = dl.partial(self.path)
        tmp.write_bytes(b"a")
        with patch.object(dl.subprocess, "run", return_value=subprocess.CompletedProcess([], 28)):
            with self.assertRaisesRegex(ValueError, "续传"):
                dl.fetch(self.home, self.asset)
        self.assertEqual(tmp.read_bytes(), b"a")

    def test_space_preflight(self):
        with patch.object(dl.shutil, "disk_usage") as disk:
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "空间不足"):
                dl.check_space(self.home, [self.asset])
        self.assertFalse(self.path.exists())

    def test_model_layout_and_manifest(self):
        assets = tuple(
            dl.Asset(a.path, a.url, self.asset.size, self.asset.digest) for a in dl.MODELS
        )
        root = self.home / "Drive A"
        for a in assets:
            path = root / a.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"abc")
        local = self.home / "local/SHA256SUMS"
        with (
            patch.object(dl, "MODELS", assets),
            patch.object(dl, "V6_MANIFEST", local),
            patch.object(dl.subprocess, "run", side_effect=AssertionError),
        ):
            dl.download_models(root, False)
            manifest = root / dl.MODEL_DIR / "SHA256SUMS"
            self.assertEqual(manifest.read_bytes(), local.read_bytes())
            self.assertEqual(len(local.read_text().splitlines()), 2)
            local.write_text("old")
            with self.assertRaisesRegex(ValueError, "清单"):
                dl.download_models(root, False)
            self.assertEqual(local.read_text(), "old")

    def test_cli_previews_leave_no_state(self):
        env = {"HOME": str(self.home), "PATH": os.environ["PATH"]}
        for args in (["install"], ["install", "splash"], ["download", "qwen4-v6"]):
            out = subprocess.check_output(
                [sys.executable, "-B", "-m", "ollupi_ai", "--dry-run", *args],
                cwd=Path(__file__).resolve().parents[1], env=env, text=True,
            )
            self.assertEqual("releases/download/" in out, args[0] == "install")
            self.assertEqual("model.safetensors" in out, args != ["install", "splash"])
        self.assertEqual(list(self.home.iterdir()), [])

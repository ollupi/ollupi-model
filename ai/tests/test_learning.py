"""Native checkpoint framing and CLI opt-in, without installing a custom engine."""

import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ollupi_ai import learning


class LearningTests(unittest.TestCase):
    def test_inspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = "0" * 64
            path = Path(tmp) / (key + ".router")
            data = struct.pack("<8sQQII64s", b"SPLRT001", 91, 2, 15, 10, key.encode())
            data += bytes(64 + 10 * 25 + 4608)
            data = bytearray(data)
            struct.pack_into("<dd", data, 96 + 32 + 150 + 3 * 16, 1.0, 2.5)
            path.write_bytes(data + hashlib.sha256(data).digest())
            self.assertEqual(learning.inspect(path), (91, 2, 15, 10, 2.5, 0.0))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                learning.inspect(path)

    def test_toggle_preserves_files_and_requires_compatible_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "learning"
            state.mkdir()
            marker = root / "enabled"
            with (
                patch.object(learning, "ENABLED", marker),
                patch.object(learning, "DIRECTORY", state),
                patch.object(learning, "RUNTIME", root),
                patch.dict(os.environ, {}, clear=True),
            ):
                self.assertFalse(learning.active("1.9.2", True))
                with self.assertRaises(ValueError):
                    learning.command(["on"], False, "1.9.2", True)
                (root / "router-build.json").write_text("{}")
                (root / "engine").mkdir()
                (root / "engine/splash").touch(mode=0o700)
                learning.command(["on"], True, "1.9.2", True)
                self.assertFalse(marker.exists())
                learning.command(["on"], False, "1.9.2", True)
                self.assertTrue(learning.active("1.9.2", True))
                self.assertFalse(learning.active("1.9.1", True))
                self.assertFalse(learning.active("1.9.2", False))
                with patch.dict(os.environ, AI_ROUTER="off"):
                    self.assertFalse(learning.active("1.9.2", True))
                learning.command(["off"], False, "1.9.2", True)
                self.assertFalse(marker.exists())
                self.assertTrue(state.is_dir())

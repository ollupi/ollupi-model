"""Stop tests never signal a real process."""

import io
import signal
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from ollupi_ai import cli, stop


class StopTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        stdout = redirect_stdout(self.output)
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)
        for name in ("os.kill", "check_port", "loading_pid", "process"):
            mock = patch("ollupi_ai.stop." + name)
            setattr(self, name.split(".")[-1], mock.start())
            self.addCleanup(mock.stop)
        self.check_port.return_value = self.loading_pid.return_value = "2345"
        runtime = stop.ROOT / "runtime/splash-test"
        self.command = (
            f"{runtime}/python/bin/python3 -u -P -m server.server /models/test "
            f"--model local/qwen4 --binary {runtime}/engine/splash --port {stop.CHAT} "
            "--served-model-name=qwen4"
        )
        self.info = ("start", self.command)
        self.process.return_value = self.info

    def test_default_stops_chat_once(self):
        self.process.side_effect = [self.info, self.info, None]
        with patch("os.umask"):
            cli.run(["stop"])
        self.check_port.assert_called_with(stop.CHAT)
        self.kill.assert_called_once_with(2345, signal.SIGTERM)
        self.assertIn("已停止", self.output.getvalue())

    def test_dry_runs(self):
        with patch("os.umask"):
            cli.run(["--dry-run", "stop"])
            cli.run(["stop", "qwen4", "--dry-run"])
        self.assertEqual(self.output.getvalue().count("PID 2345"), 2)
        self.kill.assert_not_called()

    def test_idle_and_loading(self):
        self.check_port.return_value = self.loading_pid.return_value = ""
        stop.stop([])
        self.assertIn("未运行", self.output.getvalue())
        self.loading_pid.return_value = "2345"
        with self.assertRaisesRegex(ValueError, "尚未监听"):
            stop.stop([])
        self.kill.assert_not_called()

    def test_wrong_service_or_lock(self):
        for command, lock in [
            ("python3 -m http.server", "2345"),
            (self.command.replace("local/qwen4", "local/other"), "2345"),
            (self.command, "2346"),
        ]:
            with self.subTest(command=command, lock=lock):
                self.process.return_value = ("start", command)
                self.loading_pid.return_value = lock
                with self.assertRaisesRegex(ValueError, "未识别"):
                    stop.stop([])
        self.kill.assert_not_called()

    def test_unsafe_pid(self):
        for pid in ["0", "1", "-10", "2345, 2346"]:
            self.check_port.return_value = pid
            with self.assertRaises(ValueError):
                stop.stop([])
        self.kill.assert_not_called()

    def test_listener_changed(self):
        self.check_port.side_effect = ["2345", "2346"]
        with self.assertRaisesRegex(ValueError, "已变化"):
            stop.stop([])
        self.kill.assert_not_called()

    def test_reused_pid(self):
        self.process.side_effect = [self.info, ("later", self.command)]
        with self.assertRaisesRegex(ValueError, "已变化"):
            stop.stop([])
        self.kill.assert_not_called()

    def test_timeout_does_not_escalate(self):
        with (
            patch("time.monotonic", side_effect=[0, 31]),
            self.assertRaisesRegex(ValueError, "超时"),
        ):
            stop.stop([])
        self.kill.assert_called_once_with(2345, signal.SIGTERM)

    def test_legacy_llama(self):
        with patch("shutil.which", return_value="/bin/llama-server"):
            command = (
                f"/bin/llama-server -m {stop.MAIN} --alias qwen4 --lora-scaled a "
                f"--host {stop.HOST} --port {stop.CHAT}"
            )
            self.assertTrue(stop.matches_chat("2345", command))

    def test_dual_owns_speech(self):
        self.process.side_effect = [
            (
                "start",
                (
                    f"./qwen3_asr_server --host {stop.HOST} --port {stop.OMNI} "
                    f"--model-path /models --model-name {stop.SPEECH_NAME}"
                ),
            ),
            ("parent", f"python -Bu {stop.ADAPTERS / 'dual.py'} low"),
        ]
        with (
            patch("subprocess.run") as paths,
            patch("subprocess.check_output", return_value="2344"),
        ):
            paths.return_value.stdout = f"n{stop.ROOT}/runtime/omni/server/qwen3_asr_server\n"
            with self.assertRaisesRegex(ValueError, "dual"):
                stop.stop(["asr"])
        self.kill.assert_not_called()

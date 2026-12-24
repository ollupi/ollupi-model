"""Local Swift ASR bridge. No recording, cloud requests, audio files or transcription logs."""

import base64
import io
import json
import os
import signal
import subprocess
import sys
import wave
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(os.environ["AI_HOME"])
HERE = ROOT / "runtime/dual"
MODEL = "Qwen3-ASR-0.6B-6bit"
HOST = "127.0.0.1"
ASR_PORT = int(os.getenv("ASR_PORT", "9932"))


def output(worker):
    while line := worker.stdout.readline():
        if line.startswith(b"ASR "):
            return base64.b64decode(line[4:].strip(), validate=True).decode()
    raise RuntimeError("ASR 进程已退出")


def parse_wav(data):
    with wave.open(io.BytesIO(data)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise ValueError
        if not 1600 <= w.getnframes() <= 480000:
            raise ValueError
        frames = w.readframes(w.getnframes())
        if len(frames) != w.getnframes() * 2:
            raise ValueError
        return frames


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass

    def reply(self, code, obj):
        if isinstance(obj, str):
            obj = {"error": {"message": obj}}
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid(self):
        return (
            self.headers.get("Host") in (f"{HOST}:{ASR_PORT}", f"localhost:{ASR_PORT}")
            and "Origin" not in self.headers
        )

    def do_GET(self):
        if not self.valid():
            return self.reply(403, "仅限本机客户端")
        if self.path != "/v1/models":
            return self.reply(404, "未知路径")
        self.reply(
            200,
            {
                "object": "list",
                "data": [{"id": MODEL, "object": "model", "owned_by": "local", "created": 0}],
            },
        )

    def do_POST(self):
        if not self.valid():
            return self.reply(403, "仅限本机客户端")
        if self.path != "/v1/audio/transcriptions":
            return self.reply(404, "未知路径")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 1100000 or "Transfer-Encoding" in self.headers:
                return self.reply(413, "请发送 30 秒以内的 WAV 文件")
            if self.headers.get_content_type() != "multipart/form-data":
                raise ValueError
            data = self.rfile.read(n)
            if len(data) != n:
                raise ValueError
            header = self.headers["Content-Type"].encode("ascii")
            if b"\r" in header or b"\n" in header:
                raise ValueError
            msg = BytesParser(policy=policy.default).parsebytes(
                b"Content-Type: " + header + b"\r\n\r\n" + data
            )
            fields = {
                p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
                for p in msg.iter_parts()
            }
            if fields.get("model", b"").decode().lower() not in (
                MODEL.lower(),
                "qwen3-asr",
                "whisper-1",
            ):
                return self.reply(400, "未知模型")
            pcm = parse_wav(fields["file"])
        except (ValueError, KeyError, TypeError, wave.Error, EOFError, OSError):
            return self.reply(400, "需要 0.1 至 30 秒、16 kHz、单声道 PCM16 WAV")
        worker = self.server.worker
        worker.stdin.write(base64.b64encode(pcm) + b"\n")
        worker.stdin.flush()
        self.reply(200, {"text": output(worker)})


def finish(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main():
    try:
        server = HTTPServer((HOST, ASR_PORT), Handler)
    except OSError as e:
        sys.exit(f"ASR 端口 {ASR_PORT} 无法使用，{e}")
    server.timeout = 0.5
    worker = None
    try:
        print("正在预加载 ASR…", flush=True)
        worker = subprocess.Popen(
            [HERE / "asr-worker", Path(os.environ.get("AI_ASR_DIR", ROOT / "models" / MODEL))],
            cwd=HERE,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        server.worker = worker
        if output(worker) != "ready":
            raise RuntimeError("ASR 未就绪")
        print(f"语音转写已就绪  http://{HOST}:{ASR_PORT}/v1", flush=True)
        print("仅监听本机。按 Ctrl+C 关闭本入口启动的服务。", flush=True)
        while worker.poll() is None:
            server.handle_request()
        sys.exit("子进程已退出，正在关闭本入口。")
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        finish(worker)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main()

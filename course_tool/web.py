from __future__ import annotations

import base64
import json
import secrets
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .workbench import Workbench


class AppServer(ThreadingHTTPServer):
    def __init__(self, port):
        super().__init__(("127.0.0.1", port), AppRequest)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.token = secrets.token_urlsafe(24)
        self.workbench = Workbench()


class AppRequest(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def respond(self, status, body, media="application/json; charset=utf-8"):
        content = (json.dumps(body, ensure_ascii=False, allow_nan=False)
                   if media.startswith("application/json") else body).encode()
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.headers.get("Host") != self.server.origin.removeprefix("http://"):
            self.respond(403, {"error": "请使用本地启动地址"})
        elif self.path == "/":
            page = Path(__file__).with_name("app.html").read_text(encoding="utf-8")
            self.respond(200, page.replace("__LOCAL_TOKEN__", self.server.token), "text/html; charset=utf-8")
        else:
            self.respond(404, {"error": "页面不存在"})

    def do_POST(self):
        if (self.headers.get("Origin") != self.server.origin
                or self.headers.get("X-Local-Token") != self.server.token):
            self.respond(403, {"error": "请从本地页面发起请求"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 30_000_000:
                raise ValueError("请求不能为空或超过 30 MB")
            data = json.loads(self.rfile.read(length))
            bench = self.server.workbench
            if self.path == "/describe":
                result = bench.describe(data.get("operation"))
            elif self.path == "/run":
                result = bench.run(data["operation"], data["arguments"])
            elif self.path == "/import":
                suffix = Path(data["name"]).suffix.lower()
                if suffix not in {".csv", ".tsv", ".txt", ".xlsx", ".dta", ".json"}:
                    raise ValueError("请选择支持的表格文件")
                from .data import Dataset
                from .workbench import json_value
                with tempfile.TemporaryDirectory() as directory:
                    file = Path(directory) / f"input{suffix}"
                    file.write_bytes(base64.b64decode(data["content"], validate=True))
                    frame = Dataset.read(str(file), data.get("sheet", 0)).frame
                    result = json_value(frame.to_dict(orient="records"))
            else:
                self.respond(404, {"error": "接口不存在"})
                return
            self.respond(200, result)
        except Exception as error:
            self.respond(400, {"error": f"{type(error).__name__}: {error}"})


def run_app(port, open_browser):
    with AppServer(port) as server:
        print(f"双课案例工具 {server.origin}", flush=True)
        if open_browser:
            webbrowser.open(server.origin)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

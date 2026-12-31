"""Local-only viewer. Browser requests cannot choose paths or launch commands."""

import json
import sqlite3
from .history import recent, save, restore
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .research import study


def page(report=None):
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("/*REPORT*/null", data)


def server(cache_dir, port, history=None):
    root = Path(cache_dir)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if self.path.startswith("/report/") and status == 200:
                self.send_header(
                    "Content-Disposition",
                    'attachment; filename="Strategy-Foundry-Report.html"',
                )
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            host = self.headers.get("Host", "")
            return (
                host
                in {
                    f"127.0.0.1:{self.server.server_port}",
                    f"localhost:{self.server.server_port}",
                }
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def do_GET(self):
            if not self.allowed():
                return self.reply(403, "{}")
            if self.path == "/":
                return self.reply(200, page(), "text/html")
            if self.path.startswith("/report/") and history is not None:
                from .report import render

                try:
                    data = restore(history, int(self.path.removeprefix("/report/")))
                    return self.reply(200, render(data), "text/html")
                except (ValueError, OSError, sqlite3.Error, OverflowError, KeyError):
                    return self.reply(404, '{"error":"Report unavailable"}')
            if self.path.startswith("/history"):
                try:
                    if history is None:
                        return self.reply(200, "[]")
                    data = (
                        recent(history)
                        if self.path == "/history"
                        else restore(history, int(self.path.removeprefix("/history/")))
                    )
                    return self.reply(200, json.dumps(data))
                except (ValueError, OSError, sqlite3.Error, OverflowError):
                    return self.reply(404, '{"error":"History unavailable"}')
            if self.path == "/symbols":
                return self.reply(
                    200,
                    json.dumps(
                        sorted(p.stem for p in (root / "daily").glob("*.parquet"))
                    ),
                )
            self.reply(404, "{}")

        def do_POST(self):
            if (
                not self.allowed()
                or self.path not in {"/study", "/draft"}
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply(403, "{}")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384:
                    raise ValueError("Bad request size")
                options = json.loads(self.rfile.read(length))
                if not isinstance(options, dict) or "cache_dir" in options:
                    raise ValueError("Invalid request")
                if self.path == "/draft":
                    from .ideas import draft

                    return self.reply(
                        200,
                        json.dumps(
                            draft(
                                options.get("idea"),
                                {p.stem for p in (root / "daily").glob("*.parquet")},
                            )
                        ),
                    )
                if not isinstance(options.get("benchmark"), str) or not isinstance(
                    options.get("style"), str
                ):
                    raise ValueError("Specify benchmark and style")
                name = options.pop("name", "Portfolio study")
                result = study(root, **options)
                if history is not None:
                    result["revision"] = save(history, name, result)
                payload = json.dumps(result, allow_nan=False)
            except (
                ValueError,
                TypeError,
                OSError,
                ArithmeticError,
                sqlite3.Error,
            ) as exc:
                return self.reply(400, json.dumps({"error": str(exc)}))
            self.reply(200, payload)

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(args):
    with server(args.cache_dir, args.port, args.history) as http:
        print(f"Strategy Foundry  http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0

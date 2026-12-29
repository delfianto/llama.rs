#!/usr/bin/env python3
"""Minimal HTTP subprocess fixture for tests/daemon.rs."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


class Worker(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({
            "pid": os.getpid(),
            "argv": sys.argv[1:],
            "port": self.server.server_port,
            "placement_env": os.environ.get("LLAMA_ARG_DEVICE"),
        }).encode())

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        if data.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"fixture reply"}}]}\n\n')
            time.sleep(0.5)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.end_headers()
            reply = {
                "choices": [{"message": {"role": "assistant", "content": "fixture reply"},
                             "finish_reason": "stop"}],
                "pid": os.getpid(),
            }
            self.wfile.write(json.dumps(dict(data, **reply)).encode())


HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Worker).serve_forever()

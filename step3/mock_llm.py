"""A tiny fake OpenAI-compatible server for the smoke test (no GPU, no model download).
It answers with a crude keyword heuristic, so the pipeline and scoring can be tested end to end.
Usage: python3 mock_llm.py [port]   (default 8000)"""
import json, sys, random, re
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "mock"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        u = body["messages"][-1]["content"]; r = random.Random(hash(u))
        if "(no facts recorded" in u:
            a, p = "no", 0.05
        elif "death" in u.lower() and ("fatal" in u.lower() or "death" in u.split("Question:")[-1].lower()):
            a, p = "yes", 0.9
        else:
            a = r.choice(["yes", "yes", "no", "possible"]); p = {"yes": 0.85, "no": 0.15, "possible": 0.5}[a]
        txt = json.dumps({"answer": a, "probability": p, "reason": "mock"})
        self._send({"choices": [{"message": {"role": "assistant", "content": txt}}]})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8000), H).serve_forever()

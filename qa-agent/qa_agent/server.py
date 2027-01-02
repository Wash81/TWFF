"""The background agent: a small web page that only this computer, with the secret link, can open."""

import hmac
import json
import os
import secrets
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .agent import AgentError, ask, grade
from .store import Store, data_dir, parse_entries

HOST = "127.0.0.1"  # never 0.0.0.0: other devices must not be able to connect
PORT = int(os.environ.get("QA_AGENT_PORT", "8765"))
COOKIE = "qa_agent"
MAX_BODY = 10_000_000
PAGE = Path(__file__).with_name("page.html")


def load_token() -> str:
    path = data_dir() / "token"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path.read_text().strip()
    token = secrets.token_urlsafe(32)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    return token


def link() -> str:
    return f"http://{HOST}:{PORT}/?token={load_token()}"


class Handler(BaseHTTPRequestHandler):
    server: "Server"

    def log_message(self, *args):
        pass  # request lines contain the token

    def _send(self, status: int, body: bytes = b"", kind: str = "application/json", **headers):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200):
        self._send(status, json.dumps(data).encode())

    def _valid(self, token: str) -> bool:
        return hmac.compare_digest(token.encode(), self.server.token.encode())

    def _authorized(self) -> bool:
        port = self.server.server_port
        if self.headers.get("Host") not in (f"{HOST}:{port}", f"localhost:{port}"):
            return False
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        return cookie is not None and self._valid(cookie.value)

    def do_GET(self):
        url = urlsplit(self.path)
        token = parse_qs(url.query).get("token", [""])[0]
        if url.path == "/" and token and self._valid(token):
            # Swap the link's token for a cookie so it does not stay in the address bar.
            cookie = f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000"
            return self._send(303, Location="/", Set_Cookie=cookie)
        if not self._authorized():
            return self._send(403, b"Open this page with: qa-agent link", "text/plain")
        store = self.server.store
        if url.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self._json({"history": store.history(), "entries": store.entries()})
        else:
            self._json({"error": "Not found"}, 404)

    def do_POST(self):
        if not self._authorized():
            return self._json({"error": "Not authorized"}, 403)
        # Requiring JSON stops other websites from posting here with a plain form.
        if self.headers.get_content_type() != "application/json":
            return self._json({"error": "Expected JSON"}, 415)
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Request is empty or larger than 10 MB.")
            body = json.loads(self.rfile.read(length))
            result = self._act(self.path, body)
        except KeyError as e:
            return self._json({"error": f"Missing field: {e}"}, 400)
        except (ValueError, TypeError, AttributeError) as e:
            return self._json({"error": str(e)}, 400)
        if result is None:
            return self._json({"error": "Not found"}, 404)
        self._json(result)

    def _act(self, path: str, body: dict) -> dict | None:
        store = self.server.store
        if path == "/api/ask":
            question = body["question"].strip()
            if not question:
                raise ValueError("Type a question first.")
            job = store.begin(question)
            self.server.pool.submit(self.server.answer, job, question)
            return {"id": job}
        if path == "/api/add":
            return {"saved": store.add([(body["question"], body["answer"], body.get("topic", ""))])}
        if path == "/api/import":
            is_json = body["name"].lower().endswith(".json")
            return {"saved": store.add(parse_entries(body["text"], is_json))}
        if path == "/api/quiz/next":
            return store.next_quiz(body.get("topic", ""))
        if path == "/api/quiz/check":
            entry = store.entry(int(body["id"]))
            try:
                marked = self.server.grader(entry, body["response"])
            except AgentError as e:  # still show the answer so the person can mark it
                marked = {"verdict": "", "feedback": f"{e} Compare the answers yourself."}
            return {"answer": entry["answer"], **marked}
        if path == "/api/quiz/record":
            store.record_quiz(int(body["id"]), body["knew_it"] is True)
            return {}
        if path == "/api/remove":
            return {"removed": store.remove(int(body["id"]))}
        if path == "/api/clear-history":
            store.clear_history()
            return {}
        if path == "/api/stop":
            threading.Thread(target=self.server.shutdown).start()
            return {}
        return None


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let a second copy share the port.
    allow_reuse_address = os.name != "nt"

    def __init__(self, store: Store, token: str, port: int = PORT, answerer=ask, grader=grade):
        super().__init__((HOST, port), Handler)
        self.store, self.token = store, token
        self.answerer, self.grader = answerer, grader
        self.pool = ThreadPoolExecutor(max_workers=3)

    def answer(self, job: int, question: str) -> None:
        try:
            result = self.answerer(question, self.store)
            self.store.finish(job, "done", result.text, result.sources)
        except AgentError as e:
            self.store.finish(job, "error", str(e), [])
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self.store.finish(job, "error", "Something went wrong. See agent.log for details.", [])


def serve() -> None:
    store = Store()
    server = Server(store, load_token())  # fails here if another copy holds the port
    store.fail_unfinished()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()
    sys.stderr.flush()
    os._exit(0)  # do not wait for answers still in progress

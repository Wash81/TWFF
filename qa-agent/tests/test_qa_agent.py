import http.client
import json
import threading
import time
from types import SimpleNamespace as NS

import pytest

from qa_agent import agent, server
from qa_agent.store import Store, parse_pairs


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "qa.db")


def text(value, *urls):
    return NS(type="text", text=value, citations=[NS(url=u, title="T") for u in urls] or None)


def reply(stop, *content, container=None):
    return NS(stop_reason=stop, content=list(content), container=container)


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.beta = NS(messages=self)

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0)


def test_search_ranks_stems_and_survives_odd_input(store):
    store.add([("How do I request a refund?", "Email us"), ("Opening hours?", "9 to 5")])
    assert store.search("refunds requested")[0]["answer"] == "Email us"
    assert store.search('"); DROP * OR NEAR(') == []
    assert store.search("???") == []


def test_readding_updates_answer_and_index(store):
    store.add([("Hours?", "nine")])
    store.add([("hours?", "ten")])
    assert [e["answer"] for e in store.entries()] == ["ten"]
    assert store.search("nine") == []
    assert store.remove(store.entries()[0]["id"])
    assert store.search("ten") == []


def test_parse_pairs():
    assert parse_pairs('\ufeffQuestion,Answer\nq,"a,\nb"\n', False) == [("q", "a,\nb")]
    assert parse_pairs('[{"question": "q", "answer": 4}]', True) == [("q", "4")]
    for bad, is_json in [("foo,bar\n1,2\n", False), ("question,answer\n", False), ("{}", True)]:
        with pytest.raises(ValueError):
            parse_pairs(bad, is_json)


def test_agent_uses_database_resumes_pause_and_collects_sources(store):
    store.add([("Refund window?", "30 days")])
    call = NS(type="tool_use", id="t1", input={"query": "refund"})
    client = FakeClient(
        reply("tool_use", text("Let me look. "), call),
        reply("pause_turn", text("30 days [DB 1] [DB 99]. "), container=NS(id="c1")),
        reply("end_turn", text("Law agrees.", "https://a.example", "https://a.example")),
    )
    result = agent.ask("Refunds?", store, client)
    assert result.text == "30 days [DB 1] [DB 99]. Law agrees."
    assert [s["url"] for s in result.sources] == ["", "https://a.example"]
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "t1" and "30 days" in tool_result["content"]
    assert "container" not in client.requests[1]
    assert client.requests[2]["container"] == "c1"
    assert client.requests[2]["messages"][-1]["role"] == "assistant"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_incomplete_replies_are_errors(store, stop):
    with pytest.raises(agent.AgentError):
        agent.ask("q", store, FakeClient(reply(stop, text("partial"))))


@pytest.fixture
def web(store):
    answerer = lambda q, s: agent.Answer(q.upper(), [])
    srv = server.Server(store, "secret", port=0, answerer=answerer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def request(method, path, body=None, cookie="qa_agent=secret", **headers):
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        headers = {"Content-Type": "application/json", "Cookie": cookie, **headers}
        conn.request(method, path, None if body is None else json.dumps(body), headers)
        response = conn.getresponse()
        return response, response.read()

    yield request
    srv.shutdown()
    srv.server_close()


def test_only_the_token_holder_gets_in(web):
    for path in ["/", "/api/state", "/?token=wrong"]:
        assert web("GET", path, cookie="")[0].status == 403
    assert web("GET", "/api/state", cookie="qa_agent=wrong")[0].status == 403
    assert web("POST", "/api/stop", {}, cookie="")[0].status == 403
    assert web("GET", "/api/state", Host="evil.example")[0].status == 403
    assert web("POST", "/api/stop", {}, **{"Content-Type": "text/plain"})[0].status == 415
    response, _ = web("GET", "/?token=secret", cookie="")
    assert response.status == 303 and "HttpOnly" in response.headers["Set-Cookie"]
    assert web("GET", "/")[0].status == 200


def test_ask_in_background(web):
    assert web("POST", "/api/ask", {"question": "hi"})[0].status == 200
    for _ in range(50):
        item = json.loads(web("GET", "/api/state")[1])["history"][0]
        if item["status"] != "working":
            break
        time.sleep(0.05)
    assert (item["status"], item["answer"]) == ("done", "HI")


def test_bad_requests_are_reported(web):
    for path, body in [("ask", {}), ("ask", {"question": " "}), ("ask", []), ("add", {"question": "q", "answer": ""}),
                       ("import", {"name": "x.csv", "text": "nope"})]:
        response, data = web("POST", f"/api/{path}", body)
        assert response.status == 400 and json.loads(data)["error"]

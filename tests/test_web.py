import json
import time

from starlette.testclient import TestClient

from app import server


import pytest


@pytest.fixture(scope="module")
def client():
    with TestClient(server.mcp.streamable_http_app()) as c:      # the MCP session manager may only be started once
        yield c


def test_page_info_and_models(client):
    c = client
    if True:
        assert "VAYN" in c.get("/app").text
        i = c.get("/api/info").json()
        assert i["ok"] and i["trained_gate"] and len(i["datasets"]) == 4
        assert c.get("/api/models").status_code in (200, 404)


def test_ask_compare_flow_and_trace(client):
    c = client
    if True:
        r = c.post("/api/ask", json={"question": "How many transactions are there?", "dataset": "budget", "mode": "compare"}).json()
        assert r["ok"] and r["route"]["mode"] == "single" and set(r["jobs"]) == {"team", "single"}
        for _ in range(100):
            js = {k: c.get("/api/job/" + v).json() for k, v in r["jobs"].items()}
            if all(j["status"] == "done" for j in js.values()):
                break
            time.sleep(.2)
        assert all(j["status"] == "done" for j in js.values())
        t = c.get("/api/trace/" + r["jobs"]["team"]).json()["trace"]
        assert any(e["event"] == "team_or_not_gate" for e in t)


def test_bad_input_and_file_guard(client):
    c = client
    if True:
        assert c.post("/api/ask", json={"question": "", "dataset": "budget"}).status_code == 400
        assert c.post("/api/ask", json={"question": "hi", "dataset": "nope"}).status_code == 400
        assert c.get("/files/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
        assert c.get("/files/app.py").status_code == 400

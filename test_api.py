import importlib.util, os, sys
os.environ.setdefault("APP_TOKEN", "token-teste")
os.environ.setdefault("GEMINI_API_KEY", "chave-fake-teste")
spec = importlib.util.spec_from_file_location("index", os.path.join(os.path.dirname(__file__), "..", "api", "index.py"))
mod = importlib.util.module_from_spec(spec); sys.modules["index"] = mod; spec.loader.exec_module(mod)
import httpx
from fastapi.testclient import TestClient
client = TestClient(mod.app)
H = {"Authorization": "Bearer token-teste"}

def fake(status, payload):
    return lambda url, headers, payload_: httpx.Response(status, json=payload, request=httpx.Request("POST", url))

def test_health():
    r = client.get("/health"); assert r.status_code == 200
    d = r.json(); assert d["status"] == "ok" and d["model"] == "gemini-2.5-flash-lite" and "chave" not in str(d)

def test_chat_ok(monkeypatch):
    monkeypatch.setattr(mod, "http_post_json", fake(200, {"candidates":[{"content":{"parts":[{"text":"Às suas ordens, senhor."}]}}]}))
    r = client.post("/chat", json={"message":"Oi"}, headers=H)
    assert r.status_code == 200 and "senhor" in r.json()["reply"]

def test_chat_provider_error_shows_status(monkeypatch):
    monkeypatch.setattr(mod, "http_post_json", fake(403, {"error":{"message":"API key not valid AQ.segredo123 please pass a valid API key","status":"PERMISSION_DENIED"}}))
    r = client.post("/chat", json={"message":"Oi"}, headers=H)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "403" in detail and "API key not valid" in detail and "segredo123" not in detail

def test_chat_limit_429(monkeypatch):
    monkeypatch.setattr(mod, "http_post_json", fake(429, {"error":{"message":"quota"}}))
    r = client.post("/chat", json={"message":"Oi"}, headers=H)
    assert r.status_code == 200 and "limite grátis" in r.json()["reply"]

def test_auth():
    assert client.post("/chat", json={"message":"Oi"}).status_code == 401

import os, time, requests, json

API = os.getenv("API_URL", "http://127.0.0.1:8000")

def post(mode: str, text: str):
    payload = {
        "session_id": f"smoke_{mode}_{int(time.time())}",
        "response_mode": mode,
        "messages": [{"role":"user","content": text}],
    }
    if mode == "json":
        payload["json_schema"] = {"type":"object","properties":{"answer":{"type":"string"}}, "required":["answer"]}
        payload["strict_json"] = False

    r = requests.post(f"{API}/chat", json=payload, timeout=120)
    print(mode, r.status_code, r.text[:180])

for mode in ["short","default","full","one_word","json"]:
    post(mode, f"smoke test {mode}")

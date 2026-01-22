import time, requests
payload = {
  "session_id": "mode_test_" + str(int(time.time())),
  "response_mode": "full",
  "messages": [{"role":"user","content":"mode full test"}]
}
r = requests.post("http://127.0.0.1:8000/chat", json=payload, timeout=60)
print("status:", r.status_code)
print("resp:", r.text[:200])

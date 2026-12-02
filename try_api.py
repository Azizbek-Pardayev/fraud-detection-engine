"""Quick end-to-end smoke test for the fraud API (stdlib only)."""
import json
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

URL = "http://localhost:8000"
user = f"usr_demo_{uuid.uuid4().hex[:6]}"
t0 = datetime.now(timezone.utc).replace(hour=14, minute=0, second=0, microsecond=0)


def post(path, payload):
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(URL + path) as r:
        return json.loads(r.read())


def tx(name, minutes, amount, lat, lon, country, device, category="grocery"):
    return {
        "tx_id": f"{name}_{uuid.uuid4().hex[:6]}", "user_id": user,
        "merchant_id": f"mrc_{name}", "merchant_category": category,
        "device_id": device, "country": country, "lat": lat, "lon": lon,
        "amount": amount, "event_ts": (t0 + timedelta(minutes=minutes)).isoformat(),
    }


cases = [
    ("1. Oddiy to'lov (Toshkent, 40$)", tx("a", 0, 40, 41.31, 69.28, "UZ", "dev_home")),
    ("2. Yana oddiy (Toshkent, 55$)", tx("b", 30, 55, 41.30, 69.24, "UZ", "dev_home")),
    ("3. SHUBHALI: 2 daqiqada Nyu-York, 4800$, yangi qurilma",
     tx("c", 32, 4800, 40.71, -74.00, "US", "dev_new", "electronics")),
]
for title, p in cases:
    r = post("/predict", p)
    print(f"\n{title}")
    print(f"  decision={r['decision']}  prob={r['fraud_probability']:.4f}  latency={r['latency_ms']:.1f} ms")
    for reason in r.get("reasons", []):
        print("   -", reason)
    last_id = p["tx_id"]

print("\n--- Compliance tushuntirishi (oxirgi tranzaksiya) ---")
for attempt in range(5):
    try:
        print(json.dumps(get(f"/explanation/{last_id}"), indent=2, ensure_ascii=False))
        break
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        time.sleep(1)
else:
    print("Tushuntirish topilmadi (5 urinishdan keyin).")
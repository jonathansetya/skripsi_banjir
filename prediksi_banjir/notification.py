import json
import requests
import streamlit as st

ONESIGNAL_APP_ID = st.secrets["ONESIGNAL_APP_ID"]
REST_API_KEY = st.secrets["REST_API_KEY"]
# Segmen tujuan (selama pengembangan pakai segmen uji, mis. "Test Users")
SEGMENT = st.secrets.get("ONESIGNAL_SEGMENT", "All")
# Opsional: bila diisi, notifikasi HANYA dikirim ke satu perangkat ini (Subscription ID dari dashboard OneSignal).
# Aman untuk pengujian. Hapus setelah uji agar notifikasi kembali ke segmen.
TARGET_ID = str(st.secrets.get("ONESIGNAL_TEST_SUBSCRIPTION_ID", "")).strip()

_LAST = {"status": None, "body": ""}


def respons_terakhir():
    if _LAST["status"] is None:
        return "(belum ada pengiriman)"
    return f"HTTP {_LAST['status']}: {_LAST['body']}"


def _auth():
    """Key baru OneSignal (diawali 'os_') memakai skema 'Key'; key lama memakai 'Basic'."""
    if REST_API_KEY.startswith("os_"):
        return "https://api.onesignal.com/notifications?c=push", f"Key {REST_API_KEY}"
    return "https://onesignal.com/api/v1/notifications", f"Basic {REST_API_KEY}"


def send_notification(title, message):
    """True hanya bila OneSignal benar-benar membuat notifikasi (ada id, tanpa error, penerima > 0)."""
    url, authorization = _auth()
    headers = {"Content-Type": "application/json; charset=utf-8", "Authorization": authorization}
    payload = {
        "app_id": ONESIGNAL_APP_ID,
        "headings": {"en": title},
        "contents": {"en": message},
        "priority": 10,
    }
    if TARGET_ID:
        kunci = "include_subscription_ids" if REST_API_KEY.startswith("os_") else "include_player_ids"
        payload[kunci] = [TARGET_ID]
    else:
        payload["included_segments"] = [SEGMENT]
    try:
        resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=15)
    except requests.RequestException as e:
        _LAST.update(status="galat", body=str(e)[:300])
        print("Gagal mengirim notifikasi:", e)
        return False
    _LAST.update(status=resp.status_code, body=resp.text[:300])
    print("OneSignal:", resp.status_code, resp.text[:200])
    if resp.status_code not in (200, 201):
        return False
    try:
        data = resp.json()
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    if not data.get("id"):
        return False          # permintaan diterima tapi tidak ada notifikasi yang dibuat (mis. tidak ada penerima)
    if data.get("errors"):
        return False
    if "recipients" in data and not data["recipients"]:
        return False
    return True
"""Adding cameras from the dashboard and the in-program settings: no real camera needed."""
import hashlib
import re
import socket
import threading

import pytest
import yaml
from pathlib import Path

from app import config, discovery


class FakeCamera:
    """A tiny RTSP server with digest login that knows one stream path."""

    def __init__(self, path="/Streaming/Channels/101", user="admin", password="p@ss:word/1"):
        self.path, self.user, self.password = path, user, password
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.auth_failures = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        with conn:
            buf = b""
            while True:
                try:
                    chunk = conn.recv(4096)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk
                while b"\r\n\r\n" in buf:
                    req, buf = buf.split(b"\r\n\r\n", 1)
                    conn.sendall(self._answer(req.decode()).encode())

    def _answer(self, req: str) -> str:
        method, uri = req.split()[:2]
        cseq = re.search(r"CSeq: (\d+)", req).group(1)
        if method == "OPTIONS":
            return f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nPublic: DESCRIBE\r\n\r\n"
        auth = re.search(r'Authorization: Digest username="([^"]*)".*response="([^"]*)"', req)
        if not auth:
            return (f"RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\n"
                    'WWW-Authenticate: Digest realm="cam", nonce="abc123"\r\n\r\n')
        md5 = lambda x: hashlib.md5(x.encode()).hexdigest()  # noqa: E731
        good = md5(f"{md5(f'{self.user}:cam:{self.password}')}:abc123:{md5(f'DESCRIBE:{uri}')}")
        if auth.group(1) != self.user or auth.group(2) != good:
            self.auth_failures += 1
            return f"RTSP/1.0 401 Unauthorized\r\nCSeq: {cseq}\r\nWWW-Authenticate: Digest realm=\"cam\", nonce=\"abc123\"\r\n\r\n"
        if not uri.endswith(self.path):
            return f"RTSP/1.0 404 Not Found\r\nCSeq: {cseq}\r\n\r\n"
        return f"RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\nContent-Length: 0\r\n\r\n"


def test_find_stream_with_right_login():
    cam = FakeCamera(path="/cam/realmonitor?channel=1&subtype=0")
    r = discovery.find_stream("127.0.0.1", cam.port, "admin", "p@ss:word/1")
    assert r["status"] == "ok" and r["vendor"].startswith("Dahua")
    # the password is URL-encoded so that @ : / inside it do not break the address
    assert r["url"] == f"rtsp://admin:p%40ss%3Aword%2F1@127.0.0.1:{cam.port}/cam/realmonitor?channel=1&subtype=0"


def test_find_stream_wrong_password_stops_after_one_attempt():
    cam = FakeCamera()
    assert discovery.find_stream("127.0.0.1", cam.port, "admin", "wrong") == {"status": "auth"}
    assert cam.auth_failures == 1   # cameras lock the account after several failures


def test_find_stream_channel_and_unreachable():
    cam = FakeCamera(path="/Streaming/Channels/301")
    assert discovery.find_stream("127.0.0.1", cam.port, "admin", "p@ss:word/1", channel=3)["status"] == "ok"
    assert discovery.find_stream("127.0.0.1", cam.port, "admin", "p@ss:word/1", channel=9)["status"] == "not_found"
    free = socket.socket(); free.bind(("127.0.0.1", 0)); port = free.getsockname()[1]; free.close()
    assert discovery.find_stream("127.0.0.1", port, "admin", "x")["status"] == "unreachable"


@pytest.fixture
def cfg_path(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"site_name": "X", "cameras": [
        {"id": "demo", "source": "samples/people.mp4", "lines": []},
        {"id": "door", "source": "rtsp://10.0.0.5/1"}]}), encoding="utf-8")
    return p


def test_demo_camera_is_hidden_and_added_cameras_persist(cfg_path):
    cfg = config.load_config(cfg_path)
    assert [c["id"] for c in cfg["cameras"]] == ["door"]
    cam = {"id": "cam_10_0_0_9", "name": "مدخل", "source": "rtsp://a:b@10.0.0.9:554/",
           "lines": [{"id": "door1", "points": [[0.1, 0.5], [0.9, 0.5]]}], "zones": []}
    config.add_local_camera(cfg["_cameras_file"], cam)
    again = config.load_config(cfg_path)
    assert [c["id"] for c in again["cameras"]] == ["door", "cam_10_0_0_9"]
    assert again["cameras"][1]["lines"][0]["invert"] is False
    assert config.local_camera_ids(cfg["_cameras_file"]) == {"cam_10_0_0_9"}
    assert config.set_camera_lines(cfg["_cameras_file"], "cam_10_0_0_9",
                                   [{"id": "door1", "name": "خط", "points": [[0, 0], [1, 1]], "invert": True}])
    assert config.load_config(cfg_path)["cameras"][1]["lines"][0]["invert"] is True
    assert config.remove_local_camera(cfg["_cameras_file"], "cam_10_0_0_9")
    assert not config.remove_local_camera(cfg["_cameras_file"], "door")
    assert "samples/people.mp4" in cfg_path.read_text(encoding="utf-8")   # config.yaml itself is never rewritten


def test_settings_are_validated_applied_and_kept(cfg_path):
    cfg = config.load_config(cfg_path)
    config.apply_settings(cfg, {"site_name": " شركتي ", "working_hours": {"start": "9:5", "end": "18:00", "days": [6, 0, 6]},
                                "privacy": {"retention_days": 60}, "agent": {"api_key": "sk-test"},
                                "server": {"host": "evil"}, "database": "x.db"})
    assert cfg["site_name"] == "شركتي" and cfg["working_hours"] == {"start": "09:05", "end": "18:00", "days": [0, 6]}
    assert cfg["server"]["host"] == "0.0.0.0" and cfg["database"] == "data/cctv.db"   # not editable from the page
    again = config.load_config(cfg_path)
    assert again["privacy"]["retention_days"] == 60 and again["agent"]["api_key"] == "sk-test"
    pub = config.public_settings(again)
    assert pub["agent"]["has_api_key"] is True and "api_key" not in pub["agent"] and "sk-test" not in str(pub)
    for bad in ({"working_hours": {"start": "25:00"}}, {"privacy": {"retention_days": 0}}, {"working_hours": {"days": []}}):
        with pytest.raises(ValueError):
            config.apply_settings(cfg, bad)
    assert config.load_config(cfg_path)["privacy"]["retention_days"] == 60


def test_rename_any_camera_and_keep_the_name(cfg_path):
    from fastapi.testclient import TestClient
    from app.server import create_app
    cfg = config.load_config(cfg_path)
    cfg["database"] = str(Path(cfg["_cameras_file"]).parent / "t.db")
    cam = cfg["cameras"][0]
    c = TestClient(create_app(cfg, start_cameras=False))
    r = c.put(f"/api/cameras/{cam['id']}/name", json={"name": "  مخزن\nالطابق الأول  "})
    assert r.status_code == 200 and r.json()["name"] == "مخزن الطابق الأول"
    assert cam["name"] == "مخزن الطابق الأول"
    assert [x["name"] for x in c.get("/api/cameras").json() if x["id"] == cam["id"]] == ["مخزن الطابق الأول"]
    assert c.put(f"/api/cameras/{cam['id']}/name", json={"name": "   "}).status_code == 400
    assert c.put("/api/cameras/nope/name", json={"name": "x"}).status_code == 404
    assert config.read_camera_names(cfg["_names_file"]) == {cam["id"]: "مخزن الطابق الأول"}
    again = config.load_config(cfg_path)                       # after a restart: still the new name
    assert [x["name"] for x in again["cameras"] if x["id"] == cam["id"]] == ["مخزن الطابق الأول"]


def test_dahua_camera_abilities_are_read_and_a_refused_login_stops_at_once():
    from app import camera_api

    class R:
        def __init__(self, code, text=""):
            self.status_code, self.text = code, text

    answers = {
        "/cgi-bin/magicBox.cgi?action=getDeviceType": R(200, "type=IPC-HFW3449T1-AS-PV\r\n"),
        "/cgi-bin/magicBox.cgi?action=getSoftwareVersion": R(200, "version=2.840.0000000.13.R,build:2024-01-01\r\n"),
        "/cgi-bin/devVideoAnalyse.cgi?action=getcaps&channel=1": R(200, "caps.SupportedRules=CrossLineDetection,NumberStat\r\n"),
        "/cgi-bin/configManager.cgi?action=getConfig&name=VideoAnalyseRule": R(200, "\r\n".join([
            "table.VideoAnalyseRule[0][0].Type=CrossLineDetection", "table.VideoAnalyseRule[0][0].Enable=true",
            "table.VideoAnalyseRule[0][1].Type=NumberStat", "table.VideoAnalyseRule[0][1].Enable=false"])),
        "/cgi-bin/configManager.cgi?action=getConfig&name=SmartMotionDetect": R(200, "table.SmartMotionDetect[0].Enable=true\r\n"),
    }
    asked = []
    a = camera_api.probe("10.0.0.5", "admin", "pw", get=lambda p: (asked.append(p), answers[p])[1])
    assert a["status"] == "ok" and a["model"] == "IPC-HFW3449T1-AS-PV" and a["firmware"].startswith("2.840")
    assert a["can"] == ["CrossLineDetection", "NumberStat"] and a["on"] == ["CrossLineDetection"] and a["human_motion"] is True
    asked.clear()
    a = camera_api.probe("10.0.0.5", "admin", "bad", get=lambda p: (asked.append(p), R(401))[1])
    assert a["status"].startswith("login refused") and len(asked) == 1
    assert camera_api.login_of("rtsp://ad%40m:p%3Aw@10.0.0.5:554/cam/realmonitor?channel=1&subtype=0") == ("10.0.0.5", "ad@m", "p:w")
    assert camera_api.login_of("rtsp://10.0.0.6/Streaming/Channels/101") is None


def test_settings_page_saves_with_every_alert_kind_it_shows(cfg_path):
    """2026-11-26: saving the settings failed with "notify.kinds" once fire/smoke/flame boxes were ticked."""
    import re
    from fastapi.testclient import TestClient
    from app.server import create_app
    cfg = config.load_config(cfg_path)
    cfg["database"] = str(Path(cfg["_cameras_file"]).parent / "t.db")
    shown = re.search(r"const KIND = \{(.*?)\};", (Path("app/static/index.html")).read_text(encoding="utf-8")).group(1)
    kinds = re.findall(r"(\w+):\"", shown)
    assert {"fire", "smoke", "flame", "after_hours"} <= set(kinds)
    c = TestClient(create_app(cfg, start_cameras=False))
    r = c.post("/api/settings", json={"notify": {"kinds": kinds}})
    assert r.status_code == 200, r.text
    assert r.json()["notify"]["kinds"] == kinds


def test_each_camera_can_have_its_own_sensitivity(cfg_path):
    from fastapi.testclient import TestClient
    from app.server import create_app
    cfg = config.load_config(cfg_path)
    cfg["database"] = str(Path(cfg["_cameras_file"]).parent / "t.db")
    c = TestClient(create_app(cfg, start_cameras=False))
    assert c.put("/api/cameras/door/confidence", json={"confidence": 0.3}).json()["confidence"] == 0.3
    assert c.put("/api/cameras/door/confidence", json={"confidence": 0.05}).status_code == 400
    assert c.put("/api/cameras/door/confidence", json={"confidence": "x"}).status_code == 400
    assert [x.get("confidence") for x in c.get("/api/cameras").json() if x["id"] == "door"] == [0.3]
    assert [x.get("confidence") for x in config.load_config(cfg_path)["cameras"]] == [0.3]
    assert c.put("/api/cameras/door/confidence", json={"confidence": None}).json()["confidence"] is None
    assert [x.get("confidence") for x in config.load_config(cfg_path)["cameras"]] == [None]


class _EventServer:
    """A pretend Dahua camera: its event stream sends what the test gives it (or refuses every login)."""

    def __init__(self, lines=(), refuse=False):
        import http.server
        self.asked = []
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                me.asked.append(self.path)
                if refuse:
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Digest realm="Login to cam", nonce="abc", qop="auth"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=myboundary")
                self.end_headers()
                for ln in lines:
                    self.wfile.write((ln + "\r\n").encode())
                    self.wfile.flush()
                    time.sleep(0.05)
                time.sleep(1.5)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.host = f"127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


import time  # noqa: E402


def _until(cond, s=5.0):
    end = time.time() + s
    while time.time() < end and not cond():
        time.sleep(0.02)
    return cond()


def test_camera_tells_when_it_sees_a_person():
    """Ali's cameras (DH-IPC-HDW1639T-A-IL) find people themselves ("smart motion: human") but do not count."""
    from app import camera_api
    assert camera_api.parse_event("Code=SmartMotionHuman;action=Start;index=2;data={}") == ("SmartMotionHuman", "Start", 2)
    assert camera_api.parse_event("Heartbeat") is None and camera_api.parse_event("--myboundary") is None
    assert camera_api.channel_of("rtsp://u:p@nvr/cam/realmonitor?channel=3&subtype=0") == 3
    srv = _EventServer(["--myboundary", "Content-Type: text/plain", "", "Heartbeat",
                        "Code=VideoMotion;action=Start;index=0",               # plain motion (a shadow): not a person
                        "Code=SmartMotionHuman;action=Start;index=0;data={}"])
    try:
        woke = []
        ev = camera_api.CameraEvents(srv.host, "admin", "pw", {1})
        ev.wake = woke.append
        assert _until(lambda: ev.events == 1)
        assert ev.live() and ev.sees_person(1) and not ev.sees_person(2) and woke == [1]
        assert "attach" in srv.asked[0] and "SmartMotionHuman" in srv.asked[0]
        ev.feed("Code=SmartMotionHuman;action=Stop;index=0")
        assert ev.sees_person(1)                                    # kept a few seconds after the person left
        assert not ev.sees_person(1, now=time.time() + camera_api.HUMAN_HOLD_S + 1)
        ev.stop()
    finally:
        srv.close()


def test_camera_events_refused_login_is_not_tried_again():
    from app import camera_api
    srv = _EventServer(refuse=True)
    try:
        ev = camera_api.CameraEvents(srv.host, "admin", "bad", {1})
        assert _until(lambda: ev.status.startswith("login refused"))
        n = len(srv.asked)
        time.sleep(1.0)
        assert len(srv.asked) == n <= 2 and not ev.live()       # one try (and the password answer), never again
    finally:
        srv.close()


def test_quiet_camera_is_left_alone_and_wakes_at_once(cfg_path):
    """While the camera itself sees nobody, the program looks at it only every 30 s: much less work."""
    import numpy as np
    from app import camera_api
    from app.db import Database
    from app.pipeline import QUIET_S, CameraWorker
    cfg = config.load_config(cfg_path)

    lines = []
    ev = camera_api.CameraEvents("cam", "u", "p", {1}, stream=lambda: iter(lines))
    ev.stop()
    ev.status, ev.alive_at = "listening", time.time()
    ab = camera_api.CameraAbilities()
    ab.events["c1"] = (ev, 1)
    woke = []
    ab.wake = woke.append
    ev.wake = lambda c: ab._woken(ev, c)

    cam = dict(cfg["cameras"][0], id="c1")
    w = CameraWorker(cam, cfg, Database(cfg["database"], cfg["timezone"]))
    w.abilities = ab
    calls = []

    class Det:
        busy = 0.0

        def detect(self, cam_id, frame, weight, since):
            calls.append(cam_id)
            return []
    w.detector, w._model = Det(), None
    frame = np.zeros((120, 160, 3), np.uint8)
    now = time.time()
    w.analysed_at = now - 1
    assert w._analyse(frame, now) is False and w._idle and calls == []          # camera sees nobody
    w.analysed_at = now - QUIET_S - 1
    assert w._analyse(frame, now) is True and calls == ["c1"]                    # still looked at every 30 s
    w.analysed_at = time.time() - 1
    ev.feed("Code=SmartMotionHuman;action=Start;index=0")
    assert woke == ["c1"]
    assert w._analyse(frame, time.time()) is True and calls == ["c1", "c1"]      # the camera says "person": look
    ev.alive_at = time.time() - camera_api.STALE_S - 1
    ev.active.clear()
    ev.human_at.clear()
    w.analysed_at = time.time() - 1
    assert not ab.quiet("c1")                                                    # no fresh news: not trusted
    cfg["detector"]["camera_events"] = False
    ev.alive_at = time.time()
    assert ab.quiet("c1") and not w._camera_says_nobody(time.time())            # switched off in the settings


def test_who_has_each_camera_open_on_a_phone(cfg_path, monkeypatch):
    """2026-12-02: Ali asked which cameras are open on a phone right now, and on how many phones."""
    from fastapi.testclient import TestClient
    from app import camera_api, server
    from app.server import create_app

    class R:
        def __init__(self, code, text=""):
            self.status_code, self.text = code, text

    text = "\r\n".join(["users[0].ClientAddress=192.168.1.50", "users[0].ClientType=DMSS", "users[0].Name=admin",
                        "users[0].LoginTime=2026-12-02 15:10:03", "users[1].ClientAddress=192.168.1.30",
                        "users[1].ClientType=Web3.0", "users[1].Name=admin", "users[2].ClientAddress=10.9.9.9",
                        "users[2].ClientType=RTSP", "users[2].Name=admin"])
    a = camera_api.who_is_watching("cam", "admin", "pw", get=lambda p: R(200, text))
    assert a["status"] == "ok" and [u["phone"] for u in a["users"]] == [True, False, False]
    assert camera_api.who_is_watching("cam", "admin", "bad", get=lambda p: R(401))["status"] == "login refused"
    assert camera_api.who_is_watching("cam", "admin", "pw", get=lambda p: R(404))["users"] == []

    answers = {"10.0.0.5": text, "10.0.0.9": "users[0].ClientAddress=192.168.1.51\r\nusers[0].ClientType=gDMSS\r\n"
                                              "users[0].Name=boss\r\nusers[1].ClientAddress=192.168.1.52\r\n"
                                              "users[1].ClientType=iDMSS\r\nusers[1].Name=boss2"}
    asked = []
    real = camera_api.who_is_watching

    def ask(host, user, pw):
        asked.append(host)
        return real(host, user, pw, get=lambda p: R(200, answers[host]))
    cams = [{"id": "a", "name": "Shop", "source": "rtsp://admin:pw@10.0.0.5:554/cam/realmonitor?channel=1&subtype=0"},
            {"id": "b", "name": "NVR 1", "source": "rtsp://admin:pw@10.0.0.9:554/cam/realmonitor?channel=1&subtype=0"},
            {"id": "c", "name": "NVR 2", "source": "rtsp://admin:pw@10.0.0.9:554/cam/realmonitor?channel=2&subtype=0"},
            {"id": "d", "name": "Other", "source": "rtsp://10.0.0.7/Streaming/Channels/101"}]
    ab = camera_api.CameraAbilities()
    rows = {r["id"]: r for r in ab.watchers(cams, {"10.9.9.9"}, ask=ask, name_of=lambda ip: "")}
    assert sorted(asked) == ["10.0.0.5", "10.0.0.9"]                     # a recorder is asked once
    assert rows["a"]["phones"] == 1 and rows["a"]["others"] == 1           # the program's own login is not counted
    assert [u["this_program"] for u in rows["a"]["users"]] == [False, False, True]
    assert rows["b"]["phones"] == rows["c"]["phones"] == 2 and rows["b"]["shared"]
    assert rows["d"]["status"] == "not a Dahua camera" and rows["d"]["phones"] == 0
    ab.found["a"] = {"status": "login refused (not tried again)"}
    asked.clear()
    assert {r["id"]: r for r in ab.watchers(cams, set(), ask=ask)}["a"]["status"] == "login refused"
    assert "10.0.0.5" not in asked                                         # never asks again with a refused login

    cfg = config.load_config(cfg_path)
    cfg["cameras"] = cams
    monkeypatch.setattr(camera_api, "who_is_watching", lambda h, u, p, get=None: ask(h, u, p))
    monkeypatch.setattr(server, "_own_addresses", lambda: {"10.9.9.9"})
    r = TestClient(create_app(cfg, start_cameras=False)).get("/api/cameras/watchers").json()
    assert r["phones"] == 3                                                # 1 on the camera + 2 on the recorder
    assert {c["id"]: c["phones"] for c in r["cameras"]} == {"a": 1, "b": 2, "c": 2, "d": 0}


def test_recorder_recording_a_camera_is_not_a_viewer():
    """2026-12-02 on Ali's cameras: every camera showed 2 "computers", both the recorder (DVRIP + Local)."""
    from app import camera_api

    class R:
        status_code = 200

        def __init__(self, text):
            self.text = text
    rec = "users[0].ClientAddress=10.0.0.9\r\nusers[0].ClientType=DVRIP\r\nusers[1].ClientAddress=10.0.0.9\r\nusers[1].ClientType=Local"
    nvr = ("users[0].ClientAddress=10.0.0.9\r\nusers[0].ClientType=Local\r\nusers[1].ClientAddress=10.0.0.77\r\n"
           "users[1].ClientType=DMSS\r\nusers[2].ClientAddress=\r\nusers[2].ClientType=GUI")
    answers = {"10.0.0.5": rec, "10.0.0.6": rec, "10.0.0.9": nvr}
    cams = [{"id": "a", "source": "rtsp://admin:pw@10.0.0.5/cam/realmonitor?channel=1"},
            {"id": "b", "source": "rtsp://admin:pw@10.0.0.6/cam/realmonitor?channel=1"},
            {"id": "n", "source": "rtsp://admin:pw@10.0.0.9/cam/realmonitor?channel=1"}]
    ab = camera_api.CameraAbilities()
    named = []
    rows = {r["id"]: r for r in ab.watchers(cams, set(), ask=lambda h, u, p: camera_api.who_is_watching(
        h, u, p, get=lambda path: R(answers[h])), name_of=lambda ip: named.append(ip) or "ALI-PC")}
    assert rows["a"]["others"] == 0 and rows["a"]["phones"] == 0 and rows["a"]["recorded_by"] == ["10.0.0.9"]
    assert rows["n"]["is_recorder"] and not rows["a"]["is_recorder"]
    assert rows["n"]["phones"] == 1 and rows["n"]["others"] == 0       # its own screen (GUI / Local) is not a viewer
    assert sum(u["screen"] for u in rows["n"]["users"]) == 2
    # the name of the device that has it open (only real viewers are asked about, not the recorder or its screen)
    assert named == ["10.0.0.77"]
    assert [u["device"] for u in rows["n"]["users"] if u["phone"]] == ["ALI-PC"]


def test_netbios_answer_gives_the_computer_name():
    import struct
    from app import camera_api
    head = struct.pack(">HHHHHH", 0x4B1D, 0x8400, 0, 1, 0, 0) + b"\x20" + b"C" + b"K" + b"A" * 30 + b"\x00"
    head += struct.pack(">HHIH", 0x21, 1, 0, 1 + 18 * 2)
    group = b"WORKGROUP".ljust(15) + b"\x00" + struct.pack(">H", 0x8400)
    own = b"ALI-LAPTOP".ljust(15) + b"\x00" + struct.pack(">H", 0x0400)
    assert camera_api._nbstat_name(head + b"\x02" + group + own) == "ALI-LAPTOP"
    assert camera_api._nbstat_name(b"short") == ""
    assert camera_api.device_name("8.8.8.8") == ""                   # not on the local network: nobody to ask

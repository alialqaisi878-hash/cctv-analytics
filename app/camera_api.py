"""What a camera can do by itself: many Dahua cameras find people and count them on the camera.

This reads only (model, firmware, which smart rules it has and which are switched on), once per camera, with the
same user and password the camera's video already uses. If that login is refused it stops at once and does not try
again, so a camera never locks the account. The answers are shown in the program check.

Cameras that find people themselves ("smart motion: human") also tell the program, live, when they see someone
(their event stream). While such a camera says nobody is there, the program looks at it only every 30 seconds
instead of several times a second, which leaves the computer free; the moment the camera says "person", the program
looks at once.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

log = logging.getLogger("cctv.camera_api")

TIMEOUT = 4.0
# rules a Dahua camera can run itself that tell about people
PEOPLE_RULES = ("NumberStat", "ManNumDetection", "CrossLineDetection", "CrossRegionDetection", "SmartMotionHuman",
                "FaceDetection", "StereoNumber", "QueueDetection", "CrowdDistriMap")


def login_of(source: str) -> tuple[str, str, str] | None:
    """(host, user, password) of a Dahua RTSP address, or None for anything else."""
    s = str(source or "")
    if not s.startswith("rtsp://") or "realmonitor" not in s:
        return None
    u = urlsplit(s)
    if not u.hostname:
        return None
    return u.hostname, unquote(u.username or ""), unquote(u.password or "")


# events a Dahua camera sends when it sees a person by itself (its own "smart motion: human", lines and areas)
HUMAN_EVENTS = ("SmartMotionHuman", "CrossLineDetection", "CrossRegionDetection", "FaceDetection", "ManNumDetection",
                "NumberStat")
HUMAN_HOLD_S = 10.0     # after the camera's last "person" news, the program keeps looking at it this long
STALE_S = 20.0          # no news at all (not even its heartbeat) for this long: the camera's news is not trusted


def channel_of(source: str) -> int:
    """The camera's channel in a Dahua address (1 on a camera, 1-N on a recorder)."""
    try:
        return max(1, int(parse_qs(urlsplit(str(source)).query).get("channel", ["1"])[0]))
    except (TypeError, ValueError):
        return 1


def parse_event(line: str) -> tuple[str, str, int] | None:
    """(code, Start|Stop|Pulse, channel index from 0) of one line of the camera's event stream, or None."""
    line = line.strip()
    if not line.startswith("Code="):
        return None
    parts = {}
    for p in line.split(";"):
        k, sep, v = p.partition("=")
        if sep and k in ("Code", "action", "index"):
            parts[k] = v.strip()
    try:
        idx = int(parts.get("index", "0"))
    except ValueError:
        idx = 0
    return parts.get("Code", ""), parts.get("action", ""), idx


class CameraEvents:
    """Listens to one camera's own person detection (its events), so the program looks hard at a camera only
    while that camera says a person is there. Reads only; stops for good if the login is refused."""

    def __init__(self, host: str, user: str, password: str, channels: set[int] | None = None, stream=None):
        self.host, self._auth = host, (user, password)
        self.channels = channels or {1}
        self.status = "connecting"
        self.alive_at = 0.0                     # last line of any kind (the camera's heartbeat too)
        self.human_at: dict[int, float] = {}    # channel -> last time the camera said "person"
        self.active: dict[int, set] = {}        # channel -> rules that said Start and not yet Stop
        self.events = 0
        self.wake = None                        # called with the channel when a person appears
        self._stop = threading.Event()
        self._stream = stream                   # tests pass a fake stream of lines
        threading.Thread(target=self._run, daemon=True, name=f"camera-events-{host}").start()

    def stop(self) -> None:
        self._stop.set()

    def live(self, now: float | None = None) -> bool:
        return self.status == "listening" and (now or time.time()) - self.alive_at < STALE_S

    def sees_person(self, channel: int = 1, now: float | None = None) -> bool:
        now = now or time.time()
        if self.active.get(channel):
            return True
        return now - self.human_at.get(channel, float("-inf")) < HUMAN_HOLD_S

    def feed(self, line: str) -> None:
        now = time.time()
        self.alive_at = now
        ev = parse_event(line)
        if not ev or ev[0] not in HUMAN_EVENTS:
            return
        code, action, idx = ev
        ch = idx + 1
        self.events += 1
        self.human_at[ch] = now
        rules = self.active.setdefault(ch, set())
        if action == "Stop":
            rules.discard(code)
        else:
            started = not rules
            if action == "Start":
                rules.add(code)
            if started and self.wake:
                try:
                    self.wake(ch)
                except Exception:  # noqa: BLE001
                    log.exception("camera events: wake failed")

    def _lines(self):
        if self._stream is not None:
            yield from self._stream()
            return
        import httpx
        codes = ",".join(HUMAN_EVENTS)
        url = f"http://{self.host}/cgi-bin/eventManager.cgi?action=attach&codes=[{codes}]&heartbeat=5"
        with httpx.Client(auth=httpx.DigestAuth(*self._auth), timeout=httpx.Timeout(TIMEOUT, read=30.0)) as c:
            with c.stream("GET", url) as r:
                if r.status_code == 401:
                    raise PermissionError("login refused")
                if r.status_code != 200:
                    raise LookupError(f"HTTP {r.status_code}")
                self.status = "listening"
                self.alive_at = time.time()
                yield from r.iter_lines()

    def _run(self) -> None:
        backoff = 5.0
        while not self._stop.is_set():
            try:
                for line in self._lines():
                    if self._stop.is_set():
                        return
                    if self.status != "listening":
                        self.status = "listening"
                    self.feed(line)
                    backoff = 5.0
                self.status = "disconnected"
            except PermissionError:
                self.status = "login refused (not tried again)"
                return
            except LookupError as e:
                self.status = f"camera does not send events ({e})"
                return
            except Exception as e:  # noqa: BLE001
                self.status = f"disconnected ({type(e).__name__})"
            self.active.clear()
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 120.0)


# how a camera names the program a user logged in with: phone apps (DMSS, gDMSS, iDMSS, Mobile, P2P app)
PHONE_WORDS = ("dmss", "mobile", "phone", "android", "iphone", "ipad", "p2p", "easy4ip", "imou")


def active_users(text: str) -> list[dict]:
    """Who is logged in to the camera right now, from its getActiveUserInfoAll answer."""
    rows: dict[int, dict] = {}
    for line in text.splitlines():
        m = re.match(r"\s*users\[(\d+)\]\.(\w+)=(.*)$", line)
        if m:
            rows.setdefault(int(m.group(1)), {})[m.group(2)] = m.group(3).strip()
    out = []
    for _, r in sorted(rows.items()):
        client = r.get("ClientType", "")
        out.append({"name": r.get("Name", ""), "address": r.get("ClientAddress", ""), "client": client,
                    "since": r.get("LoginTime", ""),
                    "phone": any(w in client.lower() for w in PHONE_WORDS),
                    # the device's own screen (a recorder's monitor), not someone over the network
                    "screen": client.upper() == "GUI" or r.get("ClientAddress", "") in ("", "0.0.0.0", "127.0.0.1")})
    return out


_NAMES: dict[str, tuple[float, str]] = {}          # address -> (when asked, name): asked again after 10 minutes


def _netbios_name(ip: str, timeout: float = 1.0) -> str:
    """The computer's own name (what Windows calls it), asked over the local network (NetBIOS, UDP 137)."""
    import socket
    import struct
    q = struct.pack(">HHHHHH", 0x4B1D, 0, 1, 0, 0, 0) + b"\x20" + b"CKAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" + b"\x00" \
        + struct.pack(">HH", 0x21, 1)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
        sk.settimeout(timeout)
        sk.sendto(q, (ip, 137))
        data, _ = sk.recvfrom(1024)
    return _nbstat_name(data)


def _nbstat_name(data: bytes) -> str:
    """The machine's own name from a NetBIOS "node status" answer."""
    import struct
    i = 12 + 34 + 10 + 1                        # header, the name asked about, type/class/ttl/length, how many
    for n in range(data[i - 1] if len(data) >= i else 0):
        raw = data[i + 18 * n:i + 18 * n + 18]
        if len(raw) < 18:
            break
        flags = struct.unpack(">H", raw[16:18])[0]
        if raw[15] == 0 and not flags & 0x8000:     # the machine's own (not a group's) name
            return raw[:15].decode("ascii", "replace").strip()
    return ""


def device_name(ip: str, ask=None) -> str:
    """A name for the device at this address, if the network knows one ("" when not). Phones usually only
    have a name when the router gives them one; a Windows PC tells its own name."""
    import ipaddress
    import socket
    now = time.time()
    hit = _NAMES.get(ip)
    if hit and now - hit[0] < 600:
        return hit[1]
    name = ""
    try:
        if ipaddress.ip_address(ip).is_private:
            if ask is not None:
                name = ask(ip)
            else:
                try:
                    name = socket.gethostbyaddr(ip)[0].split(".")[0]
                except OSError:
                    name = ""
                if not name or name == ip:
                    try:
                        name = _netbios_name(ip)
                    except OSError:
                        name = ""
    except ValueError:
        name = ""
    _NAMES[ip] = (now, name)
    return name


def who_is_watching(host: str, user: str, password: str, get=None) -> dict:
    """Ask the camera (or recorder) who is logged in now. Reads only; never raises."""
    import httpx
    own = get is None
    client = httpx.Client(auth=httpx.DigestAuth(user, password), timeout=TIMEOUT) if own else None
    get = get or (lambda path: client.get(f"http://{host}{path}"))
    try:
        r = get("/cgi-bin/userManager.cgi?action=getActiveUserInfoAll")
        if r.status_code == 401:
            return {"status": "login refused", "users": []}
        if r.status_code != 200:
            return {"status": f"the camera does not tell (HTTP {r.status_code})", "users": []}
        return {"status": "ok", "users": active_users(r.text)}
    except Exception as e:  # noqa: BLE001
        return {"status": f"no answer ({type(e).__name__})", "users": []}
    finally:
        if own:
            client.close()


def _kv(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def probe(host: str, user: str, password: str, get=None) -> dict:
    """Ask the camera what it is and what it can do. Never raises."""
    import httpx
    res = {"checked_at": time.time(), "status": "ok", "model": "", "firmware": "", "can": [], "on": [], "human_motion": None}
    own = get is None
    client = httpx.Client(auth=httpx.DigestAuth(user, password), timeout=TIMEOUT) if own else None
    get = get or (lambda path: client.get(f"http://{host}{path}"))
    try:
        r = get("/cgi-bin/magicBox.cgi?action=getDeviceType")
        if r.status_code == 401:
            return {**res, "status": "login refused (not tried again)"}
        if r.status_code != 200:
            return {**res, "status": f"not a Dahua camera or no web access (HTTP {r.status_code})"}
        res["model"] = _kv(r.text).get("type", r.text.strip()[:60])
        r = get("/cgi-bin/magicBox.cgi?action=getSoftwareVersion")
        if r.status_code == 200:
            res["firmware"] = _kv(r.text).get("version", "")[:60]
        r = get("/cgi-bin/devVideoAnalyse.cgi?action=getcaps&channel=1")
        if r.status_code == 200:
            found = set(re.findall(r"\b(" + "|".join(PEOPLE_RULES) + r")\b", r.text))
            res["can"] = sorted(found)
        r = get("/cgi-bin/configManager.cgi?action=getConfig&name=VideoAnalyseRule")
        if r.status_code == 200:
            kv = _kv(r.text)
            on = set()
            for k, v in kv.items():
                m = re.match(r"table\.VideoAnalyseRule\[0\]\[(\d+)\]\.Type$", k)
                if m and kv.get(f"table.VideoAnalyseRule[0][{m.group(1)}].Enable", "false") == "true":
                    on.add(v)
            res["on"] = sorted(on)
            res["can"] = sorted(set(res["can"]) | on)
        r = get("/cgi-bin/configManager.cgi?action=getConfig&name=SmartMotionDetect")
        if r.status_code == 200 and "SmartMotionDetect" in r.text:
            kv = _kv(r.text)
            res["human_motion"] = kv.get("table.SmartMotionDetect[0].Enable") == "true" and \
                kv.get("table.SmartMotionDetect[0].ObjectTypes.Human", "true") == "true"
    except Exception as e:  # noqa: BLE001
        res["status"] = f"no answer ({type(e).__name__})"
    finally:
        if own:
            client.close()
    return res


class CameraAbilities:
    """Checks each Dahua camera once, one after another, in the background."""

    def __init__(self):
        self.found: dict[str, dict] = {}
        self.events: dict[str, tuple[CameraEvents, int]] = {}     # camera -> (its event listener, its channel)
        self._listeners: dict[tuple, CameraEvents] = {}           # one listener per camera or recorder login
        self.wake = None                                          # called with the camera id when a person appears
        self._lock = threading.Lock()
        self._todo: list[tuple[str, str]] = []
        self._thread: threading.Thread | None = None

    def check(self, cam_id: str, source: str) -> None:
        if cam_id in self.found or login_of(source) is None:
            return
        with self._lock:
            if any(c == cam_id for c, _ in self._todo):
                return
            self._todo.append((cam_id, source))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="camera-abilities")
                self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._todo:
                    return
                cam_id, source = self._todo.pop(0)
            host, user, pw = login_of(source)
            self.found[cam_id] = probe(host, user, pw)
            self._listen(cam_id, source)
            log.info("camera %s abilities: %s", cam_id, {k: v for k, v in self.found[cam_id].items() if k != "checked_at"})
            time.sleep(0.5)

    def watchers(self, cameras: list[dict], own_addresses: set[str] | None = None, ask=None,
                 name_of=None) -> list[dict]:
        """For each Dahua camera: who has it open right now (phones counted apart). Each camera or recorder
        is asked once, all at the same time. A login the camera refused before is not tried again."""
        from concurrent.futures import ThreadPoolExecutor
        ask = ask or who_is_watching
        own_addresses = own_addresses or set()
        logins: dict[tuple, list] = {}
        out = []
        # the cameras and recorders themselves: a recorder recording a camera is logged in to it all day
        equipment = {g[0] for g in (login_of(str(c.get("source", ""))) for c in cameras) if g}
        for cam in cameras:
            got = login_of(str(cam.get("source", "")))
            row = {"id": cam["id"], "name": cam.get("name", cam["id"]), "status": "not a Dahua camera",
                   "phones": 0, "others": 0, "users": []}
            out.append(row)
            if got is None:
                continue
            if str((self.found.get(cam["id"]) or {}).get("status", "")).startswith("login refused"):
                row["status"] = "login refused"
                continue
            logins.setdefault(got, []).append(row)
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(logins, pool.map(lambda k: ask(*k), logins)))
        for key, rows in logins.items():
            a = answers[key]
            users = [dict(u, this_program=u["address"] in own_addresses,
                          recorder=u["address"] in equipment and u["address"] != key[0],
                          screen=u.get("screen", False) or u["address"] == key[0]) for u in a["users"]]
            for u in users:
                if u["recorder"] or u["screen"]:
                    u["phone"] = False
            for row in rows:
                row["status"] = a["status"]
                row["users"] = users
                row["host"] = key[0]
                row["shared"] = len(rows) > 1          # a recorder: the same people see all its cameras
                row["phones"] = sum(1 for u in users if u["phone"])
                row["others"] = sum(1 for u in users if not u["phone"] and not u["this_program"] and not u["recorder"]
                                    and not u["screen"])
                row["recorded_by"] = sorted({u["address"] for u in users if u["recorder"]})
        # a recorder: something other cameras are recorded by, or that says so in its model name
        # a name for each viewing device (the PC's own name, or what the router calls the phone)
        import ipaddress
        viewers = {u["address"] for r in out for u in r["users"]
                   if not (u["recorder"] or u["screen"] or u["this_program"]) and u["address"]}
        with ThreadPoolExecutor(max_workers=8) as pool:
            names = dict(zip(viewers, pool.map(name_of or device_name, viewers)))
        seen_users: set[int] = set()
        for r in out:
            if id(r["users"]) in seen_users:
                continue
            seen_users.add(id(r["users"]))
            for u in r["users"]:
                u["device"] = names.get(u["address"], "")
                try:
                    u["outside"] = bool(u["address"]) and not ipaddress.ip_address(u["address"]).is_private
                except ValueError:
                    u["outside"] = False
        recorders = {h for r in out for h in r.get("recorded_by", [])}
        for row in out:
            model = str((self.found.get(row["id"]) or {}).get("model", "")).upper()
            row["is_recorder"] = row.get("host") in recorders or "NVR" in model or "XVR" in model or "DVR" in model
        return out

    def _listen(self, cam_id: str, source: str) -> None:
        """Follow the camera's own person detection when it has it switched on."""
        a = self.found.get(cam_id) or {}
        if a.get("status") != "ok" or not (a.get("human_motion") or set(a.get("on") or []) & set(HUMAN_EVENTS)):
            return
        host, user, pw = login_of(source)
        ch = channel_of(source)
        with self._lock:
            ev = self._listeners.get((host, user))
            if ev is None:
                ev = self._listeners[(host, user)] = CameraEvents(host, user, pw, {ch})
                ev.wake = lambda c, ev=ev: self._woken(ev, c)
            ev.channels.add(ch)
            self.events[cam_id] = (ev, ch)

    def _woken(self, ev: CameraEvents, ch: int) -> None:
        if not self.wake:
            return
        for cam_id, (e, c) in list(self.events.items()):
            if e is ev and c == ch:
                self.wake(cam_id)

    def quiet(self, cam_id: str, now: float | None = None) -> bool:
        """True when the camera itself is watching for people, its news is fresh, and it sees nobody."""
        got = self.events.get(cam_id)
        if not got:
            return False
        ev, ch = got
        return ev.live(now) and not ev.sees_person(ch, now)

    def describe(self, cam_id: str) -> str:
        a = self.found.get(cam_id)
        if not a:
            return ""
        if a["status"] != "ok":
            return f"camera's own abilities: {a['status']}"
        hm = {None: "?", True: "on", False: "off"}[a["human_motion"]]
        return (f"camera's own abilities: model {a['model'] or '?'}, firmware {a['firmware'] or '?'}, "
                f"people rules it has {','.join(a['can']) or 'none'}, switched on {','.join(a['on']) or 'none'}, "
                f"human motion detection {hm}" + self._events_text(cam_id))

    def _events_text(self, cam_id: str) -> str:
        got = self.events.get(cam_id)
        if not got:
            return ", its own person news: not used"
        ev, ch = got
        now = "person now" if ev.sees_person(ch) else "nobody"
        return f", its own person news: {ev.status}, {ev.events} so far, {now}"

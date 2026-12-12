"""Small flames (a lighter) on chosen cameras: caught in a fraction of a second, not fooled by lamps or lights."""
import time

import cv2
import numpy as np

from tests.test_v11 import cfg  # noqa: F401  (fixture)

RNG = np.random.default_rng(3)


class Catch:
    id = "cam"

    def __init__(self):
        self.alerts = []

    def flame_alert(self, ts, frame, box):
        self.alerts.append((ts, box))


def _scene(i):
    """A plain room with a little camera noise and someone walking past."""
    f = np.full((432, 768, 3), (90, 100, 110), np.uint8)
    cv2.rectangle(f, (50 + 4 * i % 600, 150), (110 + 4 * i % 600, 400), (60, 70, 140), -1)
    noise = RNG.integers(-4, 5, f.shape)
    return np.clip(f.astype(int) + noise, 0, 255).astype(np.uint8)


def _lighter(f, x=384, y=140):
    h = int(RNG.uniform(5, 10))
    cv2.ellipse(f, (x, y), (max(2, h // 2), h), 0, 0, 360, (0, 140, 255), -1)
    cv2.ellipse(f, (x, y + h // 3), (1, max(1, h // 2)), 0, 0, 360, (210, 250, 255), -1)


WARM = 62.0        # the watcher says nothing in its first minute; the scenes below start after that


def _watch(cfg, draw, n=120, fps=12.0, w=None):  # noqa: F811
    from app.flame import FlameWatch
    w = w or Catch()
    fw = FlameWatch(w, cfg)
    fw.stop()
    warm = int(WARM * fps)
    for i in range(-warm, n):
        f = _scene(i)
        if i >= 0:
            draw(f, i / fps)
        fw.check(cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 1), 1000 + WARM + i / fps)
    return w.alerts


def test_lighter_for_a_third_of_a_second_is_caught(cfg):  # noqa: F811
    alerts = _watch(cfg, lambda f, t: _lighter(f) if 5.0 <= t < 5.34 else None)
    assert len(alerts) == 1
    ts, (x1, y1, x2, y2) = alerts[0]
    assert 1005.0 + WARM <= ts <= 1005.4 + WARM and x1 <= 384 <= x2 + 1 and y1 - 12 <= 140 <= y2 + 12


def test_lamps_leds_screens_and_lights_do_not_alert(cfg):  # noqa: F811
    lamp = lambda f, t: cv2.circle(f, (60, 60), 5, (150, 220, 255), -1)                                   # noqa: E731
    lamp_on = lambda f, t: cv2.circle(f, (60, 60), 5, (150, 220, 255), -1) if t >= 5 else None             # noqa: E731
    led = lambda f, t: cv2.circle(f, (700, 40), 3, (40, 40, 255), -1) if int(t * 2) % 2 else None          # noqa: E731
    phone = lambda f, t: cv2.rectangle(f, (int(100 + 40 * t), 300), (int(112 + 40 * t), 320), (255, 230, 220), -1)  # noqa: E731
    lights = lambda f, t: cv2.add(f, (60, 60, 60, 0), dst=f) if t >= 5 else None                          # noqa: E731
    for draw in (lambda f, t: None, lamp, lamp_on, led, phone, lights):
        assert _watch(cfg, draw) == []


def test_chosen_cameras_are_watched_and_alert_with_a_close_up(cfg):  # noqa: F811
    from app.db import Database
    from app.pipeline import CameraWorker

    class Notes:
        sent = []

        def queue_alert(self, kind, text, jpeg, meta=None):
            self.sent.append((kind, text, jpeg))

    cam = cfg["cameras"][0]
    w = CameraWorker(cam, cfg, Database(cfg["database"], cfg["timezone"]), notifier=Notes())
    cfg["detector"]["stream"] = "fast"
    assert not w.flame_chosen() and w._want_stream() == "fast"
    cfg["hazard"]["flame_cameras"] = [cam["id"]]
    assert w.flame_chosen() and w._want_stream() == "fast"          # light: the camera's second stream, every picture
    cfg["hazard"]["flame_full_picture"] = True
    assert w._want_stream() == "high"
    cfg["hazard"]["flame_full_picture"] = False
    w._sync_flame()
    assert w._flame is not None
    f = _scene(0)
    _lighter(f)
    w.flame_alert(time.time(), f, (380, 130, 388, 150))
    kind, text, jpeg = Notes.sent[0]
    assert kind == "flame" and "جداحة" in text and jpeg[:2] == b"\xff\xd8"
    assert [a["kind"] for a in w.db.alerts_after(0)] == ["flame"]
    cfg["hazard"]["flame_cameras"] = []
    w._sync_flame()
    assert w._flame is None


def test_at_most_four_cameras(cfg):  # noqa: F811
    from fastapi.testclient import TestClient
    from app.server import create_app
    c = TestClient(create_app(cfg, start_cameras=False))
    ok = c.post("/api/settings", json={"hazard": {"flame_cameras": ["a", "b"]}}).json()
    assert ok["hazard"]["flame_cameras"] == ["a", "b"]
    assert c.post("/api/settings", json={"hazard": {"flame_cameras": list("abcde")}}).status_code == 400


def test_camera_clock_is_not_a_flame(cfg):  # noqa: F811
    """The camera's own clock: white digits that change every second, shimmering with the compression, and the
    picture getting lighter and darker (2026-11-26: "small flame" on the clock of a daylight camera)."""
    from app.flame import FlameWatch
    cfg["hazard"]["flame_cooldown_minutes"] = 0
    w = Catch()
    fw = FlameWatch(w, cfg)
    fw.stop()
    rng = np.random.default_rng(5)
    fps = 10
    for i in range(fps * 60):
        t = i / fps
        f = np.full((360, 640, 3), 215, np.uint8)
        if int(t) % 23 < 9:
            f -= 45                                           # the camera's exposure jumps
        org = (320 + int(rng.integers(-1, 2)), 29 + int(rng.integers(-1, 2)))
        txt = f"2026-11-26 14:{52 + int(t) // 60:02d}:{int(t) % 60:02d}"
        cv2.putText(f, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(f, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        f = np.clip(f.astype(int) + rng.integers(-3, 4, f.shape), 0, 255).astype(np.uint8)
        q = int(rng.integers(35, 80))
        fw.check(cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), 1000 + t)
    assert w.alerts == []


def test_nothing_in_the_first_minute(cfg):  # noqa: F811
    """2026-11-30: a "small flame" 10 s after the program started, before it knew what is normal there."""
    from app.flame import FlameWatch
    w = Catch()
    fw = FlameWatch(w, cfg)
    fw.stop()
    fps = 25.0
    for i in range(int(fps * 20)):
        f = _scene(i)
        if i / fps >= 5:
            _lighter(f)
        fw.check(f, 1000 + i / fps)
    assert w.alerts == []


class Walker(Catch):
    """A person the people detector found, walking right to left (2026-11-29/30: warm skin, a shoe and a sunlit
    door edge next to people walking past were taken for small flames)."""
    def __init__(self):
        super().__init__()
        self._tracks = []


def _person_scene(w, legs_hot=False):
    def draw(f, t):
        x = int(600 - 60 * t)
        w._tracks = [(1, (x - 30, 120, x + 30, 400), (x, 400))]
        cv2.rectangle(f, (x - 30, 120), (x + 30, 400), (60, 60, 70), -1)
        # warm, changing patches on the person: skin, a shoe catching the sun (bright, but not white-hot)
        h = 6 + int(4 * abs(np.sin(7 * t)))
        cv2.ellipse(f, (x - 10, 380), (6, h), 0, 0, 360, (40, 150, 235) if not legs_hot else (0, 140, 255), -1)
        cv2.ellipse(f, (x + 12, 200), (4, h // 2 + 2), 0, 0, 360, (90, 180, 235), -1)
    return draw


def test_warm_patches_on_a_walking_person_are_not_a_flame(cfg):  # noqa: F811
    cfg["hazard"]["flame_cooldown_minutes"] = 0
    w = Walker()
    assert _watch(cfg, _person_scene(w), n=200, w=w) == []


def test_lighter_held_by_a_person_is_still_caught(cfg):  # noqa: F811
    w = Walker()

    def draw(f, t):
        w._tracks = [(1, (330, 100, 440, 420), (385, 420))]      # someone standing, lighting a cigarette
        cv2.rectangle(f, (330, 160), (440, 420), (60, 60, 70), -1)
        if 5.0 <= t < 5.5:
            _lighter(f)
    alerts = _watch(cfg, draw, w=w)
    assert len(alerts) == 1


def test_nothing_in_front_of_a_sunlit_door_is_a_flame(cfg):  # noqa: F811
    """2026-12-12 on Ali's shop, twice in three minutes: a shoulder, then a red shirt out in the street, moving
    in front of the open door to the sunny street. The same thing away from the door still alerts."""
    from app.flame import FlameWatch

    def run(x):
        w = Catch()
        fw = FlameWatch(w, cfg)
        fw.stop()
        fps = 12.0
        for i in range(-int(WARM * fps), 120):
            f = _scene(i)
            cv2.rectangle(f, (300, 40), (420, 200), (250, 252, 255), -1)       # the door: daylight, always there
            if i >= 0 and 5.0 <= i / fps < 5.6:
                _lighter(f, x=x, y=140)
            fw.check(cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1], 1), 1000 + WARM + i / fps)
        return w.alerts

    assert run(292) == []           # at the door's edge: light behind it
    assert len(run(600)) == 1       # the same flame in the room, away from the door

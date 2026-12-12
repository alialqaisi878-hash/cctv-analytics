"""One person detector shared by all cameras.

Every camera used to run its own copy of the model in its own thread. With many cameras (Ali has 32) those
copies fought over the processor: each analysed a picture every few seconds or not at all, so nobody was
ever counted. Now one thread runs one model for everybody, several pictures at a time, and the cameras
where something moves (or where people already are) go first. A camera where nothing happens is still
looked at every few seconds.
"""
from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import threading
import time

log = logging.getLogger("cctv.detector")

PERSON = 0  # COCO class id
TILE = 0.6  # a closer look: each quarter is this part of the picture's width and height (they overlap)
# OpenVINO hung for good when two models (people, fire) were prepared or ran at the same moment in two threads:
# every use of a model engine goes through this lock, one at a time (each run still uses all the cores)
ENGINE_LOCK = threading.RLock()


def engine_guard(model) -> "threading.RLock | contextlib.nullcontext":
    """The lock for a real model; nothing for a test's stand-in."""
    return ENGINE_LOCK if model is None or type(model).__module__.startswith("ultralytics") else contextlib.nullcontext()


def _plain_dirs(near: Path):
    """Folders for files OpenVINO must open: near the model if its path is plain, else elsewhere."""
    seen = []
    for d in (near, Path(os.environ.get("LOCALAPPDATA", "")) / "CCTVAnalytics" if os.environ.get("LOCALAPPDATA") else None,
              Path(os.environ.get("PUBLIC", "")) / "CCTVAnalytics" if os.environ.get("PUBLIC") else None,
              Path(os.environ.get("ProgramData", "")) / "CCTVAnalytics" if os.environ.get("ProgramData") else None,
              Path(tempfile.gettempdir()) / "CCTVAnalytics"):
        if d is None:
            continue
        d = d.absolute()
        if str(d).isascii() and d not in seen:
            seen.append(d)
            yield d


CLOSE_MODEL = Path(__file__).resolve().parent / "models" / "people" / "yolo11s.pt"   # the stronger model


def tile_spots(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """The 4 overlapping quarters of a picture: (x, y, width, height)."""
    tw, th = int(w * TILE), int(h * TILE)
    return [(x, y, tw, th) for y in (0, h - th) for x in (0, w - tw)]


class _Request:
    __slots__ = ("cam", "frame", "weight", "since", "done", "result", "error")

    def __init__(self, cam: str, frame, weight: float, since: float):
        self.cam, self.frame, self.weight, self.since = cam, frame, weight, since
        self.done = threading.Event()
        self.result = None
        self.error: Exception | None = None


class SharedDetector:
    TARGET_S = 1.0                              # seconds one batch should take
    def __init__(self, cfg: dict, model=None, batch: int | None = None):
        self.cfg = cfg
        self._model = model                     # tests hand in a fake model; the real one loads in the thread
        cores = os.cpu_count() or 4
        self.max_batch = batch or max(2, min(8, cores // 2))
        self.batch = batch or 2                 # grows while a batch stays quick, shrinks when it gets slow
        self._fixed = batch is not None
        self._pending: dict[str, _Request] = {}
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self.status = "starting"
        self.engine = ""                        # "openvino" (fast, normal processors) or "pytorch"
        self.rate = 0.0                         # pictures analysed per second, all cameras together
        self.batch_s = 0.0                      # seconds one batch takes
        self.busy = 0.0                         # share of the time the detector is working (1.0 = flat out)
        self.last_error = ""
        self._close = None                      # the stronger model for closer looks (loaded after the first)
        self.close_status = "not loaded"
        self._count = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="detector")
        self._thread.start()

    # ---------- used by the cameras ----------
    def detect(self, cam: str, frame, weight: float = 1.0, since: float | None = None, timeout: float = 3.0):
        """[(box, sureness), ...] for this picture, or None when a newer picture of the same camera replaced it
        or the detector did not get to it in time (the camera then tries again with its newest picture).
        weight: how urgent this camera is (movement, people); since: when it was last analysed. A camera's turn
        comes sooner the longer it has waited, times its weight, so a quiet camera is never left out."""
        req = _Request(cam, frame, weight, time.time() - 5 if since is None else since)
        with self._cond:
            old = self._pending.pop(cam, None)
            if old is not None:
                old.done.set()                  # an older picture of this camera: not worth analysing any more
            self._pending[cam] = req
            self._cond.notify()
        if not req.done.wait(timeout):
            with self._cond:
                waiting = self._pending.get(cam) is req
                if waiting:
                    del self._pending[cam]
            if waiting:
                return None
            # already being analysed: wait for it. Giving up here threw away the work of a slow PC, every time
            # (1.1.7: a batch took longer than 3 s on the owner's PC, so almost nothing was ever counted)
            if not req.done.wait(120):
                return None
        if req.error is not None:
            raise req.error
        return req.result

    def detect_tiles(self, cam: str, frame, weight: float = 1.0, since: float | None = None, timeout: float = 6.0,
                     only=None):
        """A closer look: the picture in 4 overlapping quarters (or only the ones asked for), each made as big as
        a whole picture and looked at by the stronger model when there is one, so a small, half-hidden or bent-over
        person is found. Boxes come back in the whole picture's coordinates."""
        h, w = frame.shape[:2]
        reqs = []
        since = time.time() - 5 if since is None else since
        with self._cond:
            for i, (x, y, tw, th) in enumerate(tile_spots(w, h)):
                if only is not None and i not in only:
                    continue
                key = f"{cam}#close{i}"
                old = self._pending.pop(key, None)
                if old is not None:
                    old.done.set()
                r = _Request(key, frame[y:y + th, x:x + tw], weight, since)
                self._pending[key] = r
                reqs.append((r, x, y))
            self._cond.notify()
        out = []
        end = time.time() + timeout
        for r, x, y in reqs:
            if not r.done.wait(max(end - time.time(), 0.01)):
                with self._cond:
                    if self._pending.get(r.cam) is r:
                        del self._pending[r.cam]
                        continue
                if not r.done.wait(120):
                    continue
            if r.error is not None or r.result is None:
                continue
            out += [((b[0] + x, b[1] + y, b[2] + x, b[3] + y), c) for b, c in r.result]
        return out

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def snapshot(self) -> dict:
        return {"status": self.status, "rate": round(self.rate, 1), "busy": round(self.busy, 2),
                "batch_s": round(self.batch_s, 2),
                "batch": self.batch, "engine": self.engine, "close_model": self.close_status, "waiting": len(self._pending), "error": self.last_error}

    # ---------- the detector thread ----------
    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            # half the cores: the other half decodes the cameras. Taking them all made both fight and crawl
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        except Exception:  # noqa: BLE001
            pass
        from ultralytics import YOLO  # imported lazily: heavy
        det = self.cfg["detector"]
        self._model = YOLO(det["model"])
        self._model, self.engine = self._fast(self._model, det, first=True)
        if det.get("close_model", True) and CLOSE_MODEL.exists():
            threading.Thread(target=self._load_close, daemon=True, name="detector-close").start()

    def _fast(self, model, det: dict, first: bool = False):
        """The model on the fast engine when the PC can (OpenVINO), else as it is."""
        if not self._wants_openvino(det):
            return model, "pytorch"
        if first:
            self.status = "preparing the fast engine (first start only, about a minute)"
        try:
            from ultralytics import YOLO
            path = self._openvino_model(model, det)
            fast = YOLO(str(path), task="detect")
            with ENGINE_LOCK:
                fast.predict([np.zeros((det["imgsz"], det["imgsz"], 3), np.uint8)] * 2, imgsz=det["imgsz"],
                             classes=[PERSON], verbose=False)       # proves it works before the cameras use it
            if first and not self._fixed:
                self.max_batch = 8              # OpenVINO gets faster per picture with bigger batches
            return fast, "openvino"
        except Exception as e:  # noqa: BLE001 - the normal engine still works, only slower
            self.last_error = f"fast engine not used: {type(e).__name__}: {e}"[:300]
            log.exception("OpenVINO engine could not be prepared, using PyTorch")
            return model, "pytorch"

    def _load_close(self) -> None:
        """The stronger model, in the background: the cameras are analysed with the first model meanwhile."""
        try:
            self.close_status = "loading"
            from ultralytics import YOLO
            # one engine job at a time (two at once hung OpenVINO for good): preparing it the very first time
            # takes about a minute, during which the cameras wait; after that it loads in a second
            with ENGINE_LOCK:
                model, engine = self._fast(YOLO(str(CLOSE_MODEL)), self.cfg["detector"])
            self._close, self.close_status = model, f"ready ({engine})"
        except Exception as e:  # noqa: BLE001 - closer looks then use the first model
            self.close_status = f"not used: {type(e).__name__}: {e}"[:200]
            log.exception("the stronger model for closer looks could not be loaded")

    @staticmethod
    def _wants_openvino(det: dict) -> bool:
        """OpenVINO runs the same model about 2-3 times faster on a normal processor (no graphics card)."""
        want = str(det.get("engine", "auto")).lower()
        if want == "pytorch" or str(det.get("device") or "cpu").lower() not in ("cpu", "none", ""):
            return False
        try:
            import torch
            if want == "auto" and torch.cuda.is_available():
                return False                    # a graphics card is faster still
        except Exception:  # noqa: BLE001
            pass
        try:
            import openvino  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
        return True

    @staticmethod
    def _openvino_model(model, det: dict) -> Path:
        """The model converted for OpenVINO, made once and kept. Kept in a folder whose path is plain English
        letters only: OpenVINO cannot open files under a path like D:\\برامج on Windows."""
        src = Path(getattr(model, "ckpt_path", None) or det["model"])
        name = f"{src.stem}_{det['imgsz']}_openvino_model"
        for base in _plain_dirs(src.parent):
            target = base / name
            if (target / f"{src.stem}.xml").exists():
                return target
            try:
                base.mkdir(parents=True, exist_ok=True)
                work = base / f"{src.stem}.pt"
                if work.resolve() != src.resolve():
                    shutil.copy2(src, work)
                from ultralytics import YOLO
                out = Path(YOLO(str(work)).export(format="openvino", imgsz=det["imgsz"], dynamic=True, batch=8,
                                                  half=False, verbose=False))
                shutil.rmtree(target, ignore_errors=True)
                out.rename(target)
                for f in target.glob("*.xml"):
                    if f.stem != src.stem:
                        f.rename(target / f"{src.stem}.xml")
                        f.with_suffix(".bin").rename(target / f"{src.stem}.bin")
                return target
            except OSError:
                log.warning("cannot write the fast engine to %s, trying another folder", base)
        raise RuntimeError("no folder to keep the fast engine in")

    def _run(self) -> None:
        try:
            with engine_guard(self._model):
                self._load()
            self.status = "ready"
        except Exception as e:  # noqa: BLE001
            self.status = f"model error: {e}"
            self.last_error = str(e)
            log.exception("detector model could not be loaded")
            with self._cond:                    # let the cameras show the error instead of waiting forever
                for r in self._pending.values():
                    r.error = RuntimeError(self.status)
                    r.done.set()
                self._pending.clear()
            return
        t_prev, work = time.time(), 0.0
        while not self._stop.is_set():
            with self._cond:
                while not self._pending and not self._stop.is_set():
                    self._cond.wait(1.0)
                if self._stop.is_set():
                    return
            time.sleep(0.01)                    # a moment for other cameras' pictures to join this batch
            now = time.time()
            with self._cond:
                # the longer a camera waited, the higher it climbs; moving pictures and people climb faster
                order = sorted(self._pending.values(), key=lambda r: r.weight * max(now - r.since, 0.01), reverse=True)
                take = order[:self.batch]
                for r in take:
                    del self._pending[r.cam]
            t0 = time.time()
            try:
                close = [r for r in take if "#close" in r.cam] if self._close is not None else []
                plain = [r for r in take if r not in close]
                for group, model in ((plain, self._model), (close, self._close)):
                    if group:
                        for r, dets in zip(group, self._infer([r.frame for r in group], model)):
                            r.result = dets
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {e}"[:300]
                log.exception("detector failed on %d pictures", len(take))
                for r in take:
                    r.error = e
            for r in take:
                r.done.set()
            t1 = time.time()
            work += t1 - t0
            self.batch_s = 0.8 * self.batch_s + 0.2 * (t1 - t0) if self.batch_s else t1 - t0
            if not self._fixed and take:
                # keep one batch around a second: on a slow PC a big batch kept every camera waiting too long
                each = (t1 - t0) / len(take)
                self.batch = max(1, min(self.max_batch, int(self.TARGET_S / max(each, 1e-3))))
            self._count += len(take)
            if t1 - t_prev >= 2:
                self.rate = 0.7 * self.rate + 0.3 * (self._count / (t1 - t_prev))
                self.busy = 0.7 * self.busy + 0.3 * min(work / (t1 - t_prev), 1.0)
                t_prev, work, self._count = t1, 0.0, 0

    def _infer(self, frames, model=None) -> list[list]:
        model = self._model if model is None else model
        det = self.cfg["detector"]
        # weaker guesses too (also for a camera set to be more sensitive): each camera decides which are people
        sure = min([float(det["confidence"])] + [float(c["confidence"]) for c in self.cfg.get("cameras", [])
                                                 if c.get("confidence")])
        low = min(sure, max(0.2, sure * 0.5))
        with engine_guard(model):
            res = model.predict(frames, classes=[PERSON], conf=low, imgsz=det["imgsz"], device=det.get("device"),
                                  verbose=False)
        out = []
        for r in res:
            b = r.boxes
            if b is None or len(b) == 0:
                out.append([])
                continue
            out.append([(tuple(float(v) for v in xy), float(c))
                        for xy, c in zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy().tolist())])
        return out

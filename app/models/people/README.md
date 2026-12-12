# Stronger people model

`yolo11s.pt` is Ultralytics YOLO11s (COCO), from
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt, licensed under AGPL-3.0.
The everyday model (`yolo11n`) looks at every picture; this one, about three times slower and better at people who
are small, half hidden or bent over, only takes the "closer looks" (see `CameraWorker._closer_look`).
It lives inside `app/` so that online updates deliver it (the top-level `models/` folder is never touched by updates).

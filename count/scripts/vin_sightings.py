"""VIN 카메라 영상에서 바코드 라벨 검출 시각 목록 → COUNT 미탐 후보 찾기용 (화물차 참고 목록, 절대 정답 아님).

ffmpeg(NVDEC)로 초당 --fps 장만 2048 폭으로 줄여 받아 vincode 모델로 라벨 박스를 찾는다.
출력 CSV: t(영상 시작 기준 초), conf, x1,y1,x2,y2 (2048 폭 좌표)
사용: vin_sightings.py <vin.mp4> <out.csv> [--fps 5] [--conf 0.3]
"""
import argparse, csv, subprocess, sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=5); ap.add_argument("--conf", type=float, default=0.3); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--weights", default=str(ROOT / "_model_/vincode_v3.pt"))
a = ap.parse_args()
W, H = 2048, 1080
m = YOLO(a.weights)
cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", a.src, "-an", "-vf", f"fps={a.fps},scale={W}:{H}",
       "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
n = W * H * 3; k = 0; buf = []; rows = []

def run(buf):
    rs = m.predict([b[1] for b in buf], imgsz=1280, conf=a.conf, half=True, verbose=False)
    for (t, _), r in zip(buf, rs):
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            rows.append((round(t, 2), round(c, 3), int(x1), int(y1), int(x2), int(y2)))

while True:
    raw = p.stdout.read(n)
    if len(raw) < n: break
    buf.append((k / a.fps, np.frombuffer(raw, np.uint8).reshape(H, W, 3))); k += 1
    if len(buf) == a.batch: run(buf); buf = []
    if k % 3000 == 0: print(f"  {k / a.fps / 60:.1f}분 검출 {len(rows)}", flush=True)
if buf: run(buf)
p.wait()
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["t", "conf", "x1", "y1", "x2", "y2"]); w.writerows(rows)
print(Path(a.src).name, "frames", k, "detections", len(rows))

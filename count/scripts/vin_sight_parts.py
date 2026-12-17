"""NVR VIN 카메라(cam1~4) 조각마다 라벨 박스 검출 시각 → CSV (세션 메타의 'bbox 인식 여부' 용).

현장 분석기와 같은 조건: vin261209_dark.pt, 전체 프레임 회색 → imgsz 640. conf 0.10 이상 다 적고(현장 기준 0.25),
초당 --fps 장. GPU 디코드·축소(scale_cuda 1280x720).
출력: <out>/<날짜폴더>/<cam>/<조각>.csv  열 t(조각 시작 기준 초), conf, x1,y1,x2,y2 (1280x720 좌표). 이미 있으면 건너뜀.
사용: vin_sight_parts.py <NVR 루트> <out 루트> [--fps 5] [폴더 ...]
"""
import argparse, csv, subprocess, os
from pathlib import Path
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("nvr"); ap.add_argument("out"); ap.add_argument("folders", nargs="*")
ap.add_argument("--fps", type=float, default=5); ap.add_argument("--conf", type=float, default=0.10)
ap.add_argument("--weights", default=str(ROOT / "_model_/vin261209_dark.pt")); ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
W, H = 1280, 720
m = YOLO(a.weights)
nvr, out = Path(a.nvr), Path(a.out)
dirs = [nvr / f for f in a.folders] if a.folders else sorted(p for p in nvr.iterdir() if p.is_dir() and p.name[:2] == "26")
for d in dirs:
    for cam in ("cam1", "cam2", "cam3", "cam4"):
        for f in sorted((d / cam).glob("part_*.mp4")):
            o = out / d.name / cam / (f.stem + ".csv")
            lock = o.with_suffix(".lock")
            if o.exists() or lock.exists(): continue
            o.parent.mkdir(parents=True, exist_ok=True)
            try: lock.touch(exist_ok=False)
            except FileExistsError: continue
            cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(f), "-an",
                   "-vf", f"fps={a.fps},scale_cuda={W}:{H},hwdownload,format=nv12", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 8)
            n, k, buf, rows = W * H, 0, [], []

            def run(buf):
                rs = m.predict([np.repeat(b[1][:, :, None], 3, 2) for b in buf], imgsz=640, conf=a.conf, half=True, verbose=False)
                for (t, _), r in zip(buf, rs):
                    for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                        rows.append((round(t, 2), round(c, 3), int(x1), int(y1), int(x2), int(y2)))
            while True:
                raw = p.stdout.read(n)
                if len(raw) < n: break
                buf.append((k / a.fps, np.frombuffer(raw, np.uint8).reshape(H, W))); k += 1
                if len(buf) == a.batch: run(buf); buf = []
            if buf: run(buf)
            p.wait()
            if k == 0: print("decode fail", f, flush=True); lock.unlink(missing_ok=True); continue
            tmp = o.with_suffix(".tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["t", "conf", "x1", "y1", "x2", "y2"]); w.writerows(rows)
            os.replace(tmp, o); lock.unlink(missing_ok=True)
            print(d.name, cam, f.name, "frames", k, "boxes", len(rows), flush=True)
print("SIGHT_DONE", flush=True)

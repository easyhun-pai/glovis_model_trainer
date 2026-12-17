"""미검출 후보 시각의 카운트 카메라(NVR cam5) 장면 모음 — 후보마다 통과 추정 시각 −1.5/−0.5/+0.5/+1.5 초 4장.

입력: 후보 CSV (t_cross = 실제 시각 epoch, 열 이름 hms·dir·code·near_any 등은 있으면 글자로 표시), NVR 오프셋(초)
출력: OUT.jpg (후보 1행씩, 20행마다 파일 나눔: OUT_00.jpg …)
사용: miss_sheet.py CAND.csv 261208 266 OUT
      miss_sheet.py CAND.csv VIDEO.mp4 FPS OUT   (재생 영상에서 frame 열로 바로 찾기)
"""
import csv, json, re, subprocess, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "data/NVR/meta_src"
cand, folder, off, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
TW, TH, DT = 480, 270, (-1.5, -0.5, 0.5, 1.5)
parts = []
for k, v in json.loads((SRC / "durations.json").read_text()).items():
    if not k.endswith("|v2") or f"{folder}" not in k or "cam5" not in k: continue
    d, s0, _ = v; p = Path(k.split("|")[0]); m = re.search(r"part_(\d{6})", p.name)
    if not d: continue
    day = "20" + folder[:2] + "-" + folder[2:4] + "-" + folder[4:6]
    t0 = s0 or datetime.strptime(day + m.group(1), "%Y-%m-%d%H%M%S").timestamp()
    parts.append((t0, t0 + d, p if p.is_absolute() else ROOT / p))
parts.sort()


VID = folder.endswith(".mp4")
if VID: parts = [(0.0, 1e9, Path(folder))]


def frame(tn):
    for t0, t1, p in parts:
        if t0 <= tn <= t1:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{tn - t0:.2f}", "-i", str(p), "-frames:v", "1",
                                "-vf", f"scale={TW}:{TH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
            if len(r) >= TW * TH * 3: return np.frombuffer(r[:TW * TH * 3], np.uint8).reshape(TH, TW, 3).copy()
    return None


rows = list(csv.DictReader(open(cand, encoding="utf-8-sig")))
lines = []
for r in rows:
    tn = int(r["frame"]) / off if VID else float(r["t_cross"]) + off
    ims = []
    for d in DT:
        im = frame(tn + d)
        if im is None: im = np.full((TH, TW, 3), 30, np.uint8); cv2.putText(im, "no video", (160, 140), 0, 1, (200, 200, 200), 2)
        cv2.putText(im, f"{d:+.1f}s", (8, 24), 0, 0.7, (0, 255, 255), 2); ims.append(im)
    bar = np.full((34, TW * 4, 3), 20, np.uint8)
    txt = " | ".join(str(r.get(k, "")) for k in ("hms", "dir", "code", "cam", "near_any", "note") if r.get(k))
    cv2.putText(bar, txt.encode("ascii", "replace").decode(), (8, 24), 0, 0.7, (255, 255, 255), 2)
    lines.append(np.vstack([bar, np.hstack(ims)]))
for i in range(0, len(lines), 20):
    cv2.imwrite(f"{out}_{i // 20:02d}.jpg", np.vstack(lines[i:i + 20]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print(out, len(lines))

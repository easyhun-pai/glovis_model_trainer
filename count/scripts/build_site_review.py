"""현장 영상(배포 Counter 결과) 검수 페이지 데이터: 이벤트마다 통과 클립 + 썸네일 2컷 + 사전 라벨.

입력: <run>/<영상>/events.csv, ev/*.jpg (count site_run 결과), data/COUNT/<영상>_rtspcam.mp4, data/COUNT/lines_site_draft.json
출력: <out>/items.json, a/###.jpg (아틀라스), clips/c###.mp4 (통과 ±1.5초, 1280x720 10fps, 최대 24대씩)
사전 라벨: 선적·화물 → cargo, 작업차 제외 → safety, 하역 방향 화물 판정 → work (선적만 하는 날이라 장비·트럭일 가능성이 큼)
클립 표시: 빨간 선 = 기준선(통과 시점부터 노란색), 초록 박스 = 이 이벤트의 차량(통과 순간 박스에서 IoU 로 앞뒤 추적)
사용: build_site_review.py <run_dir> <out_dir> <영상>...
"""
import json, subprocess, sys
from collections import defaultdict
from pathlib import Path

import cv2, numpy as np, pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
run, out, vids = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:]
FPS, HALF, W, H = 10, 1.5, 1280, 720; N = int(2 * HALF * FPS); MAX_N, MAX_B = 24, 14 * 1048576
TW, TH, COLS, ROWS = 480, 340, 8, 6
TMP = out / "clips/_t"; TMP.mkdir(parents=True, exist_ok=True); (out / "a").mkdir(parents=True, exist_ok=True)
for f in (out / "a").glob("*.jpg"): f.unlink()
lines = json.load(open(ROOT / "data/COUNT/lines_site_draft.json", encoding="utf-8"))
det = YOLO(str(ROOT / "_model_/count/trt/yolo26m_384x640_b1_NVIDIAGeForceRTX2080SUPER_trt10.13.3.9.1.engine"), task="detect")
PRE = {("load", "cargo"): "cargo", ("unload", "cargo"): "work", ("load", "exclude"): "safety", ("unload", "exclude"): "safety"}


def enc(path):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
                             "-c:v", "libx264", "-preset", "medium", "-crf", "33", "-g", str(FPS), "-keyint_min", str(FPS), "-sc_threshold", "0", "-bf", "0",
                             "-threads", "2", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000", str(path)], stdin=subprocess.PIPE)


def fit(im):
    t = np.full((TH, TW, 3), 16, np.uint8)
    if im is None: return t
    s = min(TW / im.shape[1], TH / im.shape[0]); q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y, x = (TH - q.shape[0]) // 2, (TW - q.shape[1]) // 2; t[y:y + q.shape[0], x:x + q.shape[1]] = q; return t


def best_crop(sheet):
    """판정 크롭 시트(검은 2px 경계로 이어 붙임)에서 가장 큰 크롭."""
    if sheet is None: return None
    dark = sheet.max(axis=(0, 2)) < 30; segs, s = [], None
    for x, d in enumerate(list(dark) + [True]):
        if not d and s is None: s = x
        if d and s is not None: segs.append((s, x)); s = None
    if not segs: return sheet
    a, b = max(segs, key=lambda r: r[1] - r[0]); return sheet[:, a:b]


def yellow_box(shot, sx):
    m = (shot[..., 0] < 90) & (shot[..., 1] > 200) & (shot[..., 2] > 200)
    ys, xs = np.nonzero(m)
    if len(xs) < 20: return None
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float) * sx


def iou(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1]); x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i + 1e-9)


def chain(boxes0, dets):
    """가운데 프레임 박스에서 시작해 앞뒤로 IoU 최대 박스를 이어간다."""
    res = [None] * N; c = N // 2
    def pick(ref, d):
        if ref is None or not len(d): return None
        u = iou(ref, d); k = int(np.argmax(u)); return d[k] if u[k] >= 0.25 else None
    res[c] = pick(boxes0, dets[c]) if boxes0 is not None else None
    if res[c] is None: res[c] = boxes0
    for rng in (range(c + 1, N), range(c - 1, -1, -1)):
        ref = res[c]
        for j in rng:
            b = pick(ref, dets[j]); res[j] = b
            if b is not None: ref = b
    return res


items, buf, atlas = [], [], 0
def write():
    global atlas, buf
    if not buf: return
    while len(buf) < COLS * ROWS: buf.append(np.full((TH, TW, 3), 16, np.uint8))
    cv2.imwrite(str(out / "a" / f"{atlas:03d}.jpg"), np.vstack([np.hstack(buf[i:i + COLS]) for i in range(0, len(buf), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 76])
    atlas += 1; buf = []


clip_paths = []
for v in vids:
    ev = pd.read_csv(run / v / "events.csv", encoding="utf-8-sig"); evd = run / v / "ev"
    cap = cv2.VideoCapture(str(ROOT / "data/COUNT" / f"{v}_rtspcam.mp4")); fps = cap.get(cv2.CAP_PROP_FPS); VW = int(cap.get(3))
    A, B = (np.array(p, float) * W / VW for p in lines[f"{v}_rtspcam"]["line"])
    need = defaultdict(list); clips = {}
    for r in ev.itertuples():
        shot = cv2.imread(str(evd / f"{r.file}.jpg")); crops = cv2.imread(str(evd / f"{r.file}_crops.jpg"))
        k = len(items); p = PRE[(r.op, r.decision)]
        items.append(dict(v=v, id=str(r.no), g=p, t=r.time, d=r.op, p=p, why=r.reason, a=atlas, i=len(buf) // 2))
        buf += [fit(shot), fit(best_crop(crops))]
        if len(buf) == COLS * ROWS: write()
        f0 = int(round(r.sec * fps)); box = yellow_box(shot, W / shot.shape[1]) if shot is not None else None
        idx = [int(round(f0 + (j - N / 2) * fps / FPS)) for j in range(N)]
        clips[k] = dict(box=box, ims=[None] * N, dets=[None] * N, left=N)
        for j, f in enumerate(idx): need[max(0, f)].append((k, j))
    fi, end = -1, max(need); cache = {}
    while fi < end:
        if not cap.grab(): break
        fi += 1
        if fi not in need: continue
        im = cv2.resize(cap.retrieve()[1], (W, H), interpolation=cv2.INTER_AREA)
        r0 = det.predict(im, imgsz=(384, 640), conf=0.2, classes=[2, 5, 7], verbose=False, half=True)[0]
        d = r0.boxes.xyxy.cpu().numpy()
        for k, j in need.pop(fi):
            c = clips[k]; c["ims"][j] = im; c["dets"][j] = d; c["left"] -= 1
            if c["left"] == 0:
                bx = chain(c["box"], c["dets"]); path = TMP / f"{k:05d}.mp4"; p = enc(path)
                for jj in range(N):
                    o = c["ims"][jj].copy(); col = (0, 230, 255) if jj >= N / 2 else (40, 40, 240)
                    cv2.line(o, tuple(A.astype(int)), tuple(B.astype(int)), col, 3, cv2.LINE_AA)
                    b = bx[jj]
                    if b is not None:
                        cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (70, 220, 70), 2, cv2.LINE_AA)
                        cv2.circle(o, (int((b[0] + b[2]) / 2), int(b[3])), 6, (0, 230, 255), -1, cv2.LINE_AA)
                    p.stdin.write(o.tobytes())
                p.stdin.close(); p.wait(); clips[k] = None
    for k, c in clips.items():  # 영상 끝에서 모자란 프레임은 있는 장면으로 채움
        if c is None: continue
        have = [im for im in c["ims"] if im is not None] or [np.zeros((H, W, 3), np.uint8)]; p = enc(TMP / f"{k:05d}.mp4")
        for jj in range(N): p.stdin.write((c["ims"][jj] if c["ims"][jj] is not None else have[-1]).tobytes())
        p.stdin.close(); p.wait()
    print(v, len(ev), flush=True)
write()

for f in (out / "clips").glob("c*.mp4"): f.unlink()
paths = [TMP / f"{k:05d}.mp4" for k in range(len(items))]; groups, cur, size = [], [], 0
for k, p in enumerate(paths):
    b = p.stat().st_size
    if cur and (len(cur) == MAX_N or size + b > MAX_B): groups.append(cur); cur, size = [], 0
    cur.append(k); size += b
if cur: groups.append(cur)
for c, g in enumerate(groups):
    lst = TMP / "list.txt"; lst.write_text("".join(f"file '{paths[k].as_posix()}'\n" for k in g), encoding="utf8")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out / "clips" / f"c{c:03d}.mp4")], check=True)
    for n, k in enumerate(g): items[k]["c"] = c; items[k]["n"] = n
json.dump(dict(items=items, tile=[TW, TH], grid=[COLS, ROWS], atlases=atlas, chunks=len(groups), blobs=[], dur=2 * HALF),
          open(out / "items.json", "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
S = [f.stat().st_size for f in (out / "clips").glob("c*.mp4")]
print(len(items), "items", atlas, "atlases", len(S), "chunks", round(sum(S) / 1048576, 1), "MB, max", round(max(S) / 1048576, 2), "MB")

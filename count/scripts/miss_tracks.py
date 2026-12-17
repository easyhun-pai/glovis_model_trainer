"""COUNT 미검출 후보 ② — 재생(replay_debug.py) 추적 기록에서, 램프를 따라 움직였지만 어떤 이벤트 체인에도 안 들어간 트랙.

조건: 이벤트 체인에 없는 트랙 중 길이 ≥ MIN_F 처리 프레임, 박스 중심 이동 ≥ MIN_MOVE px, 기준선 선분까지 거리 ≤ NEAR px 에 들어온 적 있음.
같은 시각 체인 박스와 IoU ≥ 0.3 이 한 번이라도 있으면(같은 차의 다른 조각) 뺌. 3초 안 후보는 하나로 묶음.
입력: RUN/{tracks.csv, chains.json, events.csv}, 기준선, 영상 시작 실제 시각(NVR 시각 − 오프셋)
출력: RUN/miss_tracks.csv (t_cross = 실제 시각 epoch, 가장 선에 가까웠던 프레임)
사용: miss_tracks.py RUN --line x1,y1,x2,y2 --start "2026-12-12 10:55:53" --off 219 --fps 30 [--from "12:25" --to "16:22"]
"""
import argparse, csv, json, math, time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--line", required=True); ap.add_argument("--start", required=True)
ap.add_argument("--off", type=float, required=True); ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--from", dest="t_from", default=None); ap.add_argument("--to", dest="t_to", default=None)
ap.add_argument("--min-f", type=int, default=8); ap.add_argument("--min-move", type=float, default=150); ap.add_argument("--near", type=float, default=60)
a = ap.parse_args()
R = Path(a.run); x1, y1, x2, y2 = map(float, a.line.split(","))
t0 = time.mktime(time.strptime(a.start, "%Y-%m-%d %H:%M:%S")) - a.off       # 영상 첫 프레임 실제 시각
day = a.start[:10]
lim = [datetime.strptime(f"{day} {s}", "%Y-%m-%d %H:%M").timestamp() if s else None for s in (a.t_from, a.t_to)]


def seg_dist(px, py):
    dx, dy = x2 - x1, y2 - y1; u = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - x1 - u * dx, py - y1 - u * dy)


def iou(a_, b_):
    ix = max(0, min(a_[2], b_[2]) - max(a_[0], b_[0])); iy = max(0, min(a_[3], b_[3]) - max(a_[1], b_[1])); i = ix * iy
    return i / ((a_[2] - a_[0]) * (a_[3] - a_[1]) + (b_[2] - b_[0]) * (b_[3] - b_[1]) - i + 1e-9)


ch = json.loads((R / "chains.json").read_text())
in_chain = {t for c in ch.values() for t in c["chain"]}
cbox = defaultdict(list)                        # frame -> 체인 박스
for c in ch.values():
    for f, b in c["boxes"].items(): cbox[int(f)].append(b)
tr = defaultdict(list)
with open(R / "tracks.csv") as f:
    for r in csv.DictReader(f):
        tid = int(r["tid"])
        if tid in in_chain: continue
        tr[tid].append((int(r["frame"]), *(float(r[k]) for k in ("x1", "y1", "x2", "y2")), float(r["conf"])))
cand = []
for tid, rows in tr.items():
    if len(rows) < a.min_f: continue
    cs = [((r[1] + r[3]) / 2, r[4]) for r in rows]             # 아래 가운데 (바퀴 위치)
    move = math.hypot(cs[-1][0] - cs[0][0], cs[-1][1] - cs[0][1])
    if move < a.min_move: continue
    ds = [seg_dist(*c) for c in cs]; k = min(range(len(ds)), key=ds.__getitem__)
    if ds[k] > a.near: continue
    if any(iou(r[1:5], b) >= 0.3 for r in rows for b in cbox.get(r[0], ())): continue
    fr = rows[k][0]; t = t0 + fr / a.fps
    if (lim[0] and t < lim[0]) or (lim[1] and t > lim[1]): continue
    w = rows[k][3] - rows[k][1]; h = rows[k][4] - rows[k][2]
    cand.append({"t_cross": round(t, 1), "frame": fr, "tid": tid, "n": len(rows), "move": round(move), "dist": round(ds[k]),
                 "box": f"{w:.0f}x{h:.0f}", "conf": round(max(r[5] for r in rows), 2)})
cand.sort(key=lambda c: c["t_cross"]); out = []
for c in cand:
    if out and c["t_cross"] - out[-1]["t_cross"] < 3: out[-1]["tid"] = f"{out[-1]['tid']}+{c['tid']}"; continue
    out.append(c)
for c in out: c["hms"] = datetime.fromtimestamp(c["t_cross"]).strftime("%H:%M:%S"); c["note"] = f"tid {c['tid']} n{c['n']} mv{c['move']} d{c['dist']} {c['box']} c{c['conf']}"
with open(R / "miss_tracks.csv", "w", encoding="utf-8-sig", newline="") as f:
    w_ = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["t_cross"]); w_.writeheader(); w_.writerows(out)
print("체인 밖 트랙", len(tr), "후보", len(out))

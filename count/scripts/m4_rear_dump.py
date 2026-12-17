"""rc-m4 뒤쪽 번호판 데이터: 램프 영상을 배포 COUNT 엔진(count/deploy/app)으로 다시 돌려 선적 방향 차량의 판정 크롭(최대 8장)을 전부 저장한다.
판정 크롭 1장(가운데)은 차가 카메라 앞이라 뒷면이 안 보여서, 멀리서 다가올 때의 크롭이 필요하다.
    python m4_rear_dump.py VIDEO OUTDIR --line x1,y1,x2,y2 [--start "2026-12-07 09:36:35"]
출력: OUTDIR/<영상>_<frame>_<k>.jpg + OUTDIR/<영상>.jsonl (frame, op, t, decision, reason, files)
"""
import argparse, json, sys, time, threading
from pathlib import Path
import cv2
APP = Path(__file__).resolve().parents[1] / "deploy/app"; sys.path.insert(0, str(APP))
import core  # noqa
from ffdec import FrameSelector  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("out"); ap.add_argument("--line", required=True)
ap.add_argument("--start"); ap.add_argument("--op", default="load"); a = ap.parse_args()
cfg = json.loads((APP.parent / "config.json").read_text(encoding="utf-8"))
cfg["models"] = {"vehicle": str(APP.parent.parent / "models/yolo26m.pt") if (APP.parent.parent / "models/yolo26m.pt").exists() else str(APP.parents[2] / "_model_/count/yolo26m.pt"),
                 "marks": str(APP.parent.parent / "models/marks_r3.pt")}
cfg["use_trt"] = False; cfg["_log"] = lambda *x: None
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = Path(a.video).stem
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
t0 = time.mktime(time.strptime(a.start, "%Y-%m-%d %H:%M:%S")) if a.start else 0
x1, y1, x2, y2 = (float(v) for v in a.line.split(","))
rows, lock = [], threading.Lock()
cnt = core.Counter(cfg, W, H, fps, [[x1, y1], [x2, y2]], 1)
real_put = cnt.mw.q.put
def put(job):
    if job is None: return real_put(None)
    ev, cs, cb = job
    if a.op in ("any", ev.get("op")):
        files = []
        for k, c in enumerate(cs):
            f = f"{stem}_{ev['frame']}_{k}.jpg"; cv2.imwrite(str(out / f), c["img"], [cv2.IMWRITE_JPEG_QUALITY, 92]); files.append(f)
        print("saved", ev["frame"], len(files), flush=True)
        def cb2(ev2, dec, reason, marks, dt, _cb=cb, _files=files):
            with lock: rows.append(dict(frame=ev2["frame"], op=ev2["op"], t=time.strftime("%H:%M:%S", time.localtime(t0 + ev2["frame"] / fps)) if t0 else None,
                                        decision=dec, reason=reason, files=_files))
            return _cb(ev2, dec, reason, marks, dt)
        return real_put((ev, cs, cb2))
    return real_put(job)
cnt.mw.q.put = put
sel = FrameSelector(fps, cfg.get("process_fps", 15)); fi = -1
while True:
    ok, img = cap.read()
    if not ok: break
    fi += 1
    if sel.take(fi): cnt.process(fi, img)
cnt.close()
with open(out / f"{stem}.jsonl", "w", encoding="utf-8") as f:
    for r in sorted(rows, key=lambda r: r["frame"]): f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(stem, "events", len(rows), flush=True)

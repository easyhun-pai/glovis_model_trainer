"""램프 영상을 배포 COUNT 엔진(count/deploy/app/core.py)으로 다시 돌려 이벤트와 추적 기록을 남긴다 (오탐 원인 분석·규칙 검증용).

    python replay_debug.py VIDEO OUT --line x1,y1,x2,y2 [--yard 1] [--start "2026-12-14 17:30:00"] [--from-s 0] [--to-s 0]
                           [--marks count/models/marks_r4.pt] [--params '{"key": value}'] [--no-marks]

- 현장과 같은 config.json params, process_fps 프레임 선택, 기준선·야드 쪽을 쓴다. --params 로 규칙 값만 바꿔 비교할 수 있다.
- --start: 영상 첫 프레임의 실제 시각 (NVR 이름 시각, 시계 차이는 이벤트 시각으로 맞춘다).
- 출력: OUT/events.csv (no, frame, t, op, decision, reason, n_crops, chain), OUT/tracks.csv (처리 프레임마다 원본 트랙 박스와 조각 번호),
        OUT/chains.json (이벤트별 체인 조각 → 프레임별 박스).
"""
import argparse, csv, json, sys, time, threading
from pathlib import Path

import cv2

APP = Path(__file__).resolve().parents[1] / "deploy/app"; sys.path.insert(0, str(APP))
import core  # noqa: E402
from ffdec import FrameSelector  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--line", required=True); ap.add_argument("--yard", type=int, default=1)
    ap.add_argument("--start", default=None); ap.add_argument("--from-s", type=float, default=0); ap.add_argument("--to-s", type=float, default=0)
    ap.add_argument("--marks", default=str(ROOT / "count/models/marks_r4.pt")); ap.add_argument("--no-marks", action="store_true")
    ap.add_argument("--params", default=None, help="config params 덮어쓰기 (JSON)")
    ap.add_argument("--trt", action="store_true", help="TensorRT FP16 (현장과 같은 추론)")
    ap.add_argument("--phase", type=int, default=0, help="프레임 선택 위상 (현장 실행 시작 프레임에 따라 짝/홀이 달라짐)")
    ap.add_argument("--drop", type=float, default=0.0, help="처리 프레임을 이 확률로 추가로 버림 (실시간 드롭 흉내)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = json.loads((APP.parent / "config.json").read_text(encoding="utf-8"))
    if a.params: cfg["params"].update(json.loads(a.params))
    veh = ROOT / "_model_/count/yolo26m.pt"
    cfg["models"] = {"vehicle": str(veh), "marks": a.marks}
    cfg["use_tensorrt"] = a.trt; cfg["_log"] = lambda *x: print(*x, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    t0 = time.mktime(time.strptime(a.start, "%Y-%m-%d %H:%M:%S")) if a.start else 0.0
    x1, y1, x2, y2 = (float(v) for v in a.line.split(","))
    cnt = core.Counter(cfg, W, H, fps, [[x1, y1], [x2, y2]], a.yard)
    if a.no_marks:  # 판정 생략 (통과만 볼 때 빠르게)
        real_put = cnt.mw.q.put  # 종료 신호(None)는 원래 큐로 — 안 그러면 close() 의 join 에서 영원히 대기
        cnt.mw.q.put = lambda job: job[2](job[0], "skip", "", {}, 0.0) if job else real_put(job)

    tracks = []
    real_add = core.RawTrack.add
    def add(self, row, *a):
        real_add(self, row, *a)
        tracks.append((int(row[0]), self.tid, self.k, *(round(float(v), 1) for v in row[3:7]), round(float(row[2]), 3)))
    core.RawTrack.add = add

    chains, lock = {}, threading.Lock()
    real_emit = cnt.emit
    def emit(c, fr, op, now_f, final):
        n0 = cnt.n_events
        real_emit(c, fr, op, now_f, final)
        if cnt.n_events > n0:
            with lock: chains[cnt.n_events] = dict(chain=list(map(int, c)), frame=int(fr), op=op, emit_frame=int(now_f), final=final,
                                                    boxes={int(k): [round(float(v), 1) for v in b] for k, b in cnt.chain_boxes(c).items()})
    cnt.emit = emit

    import random; rng = random.Random(a.seed)
    sel = FrameSelector(fps, cfg.get("process_fps", 15)); fi = -1
    f_from, f_to = int(a.from_s * fps), int(a.to_s * fps) if a.to_s else None
    if f_from: cap.set(cv2.CAP_PROP_POS_FRAMES, f_from); fi = f_from - 1
    t_wall = time.time()
    while True:
        ok, img = cap.read()
        if not ok: break
        fi += 1
        if f_to is not None and fi > f_to: break
        if sel.take(fi + a.phase) and not (a.drop and rng.random() < a.drop): cnt.process(fi, img)
        if fi % (int(fps) * 60) == 0: print(f"{fi / fps:.0f}s events {cnt.n_events} ({time.time() - t_wall:.0f}s)", flush=True)
    cnt.close()

    ts = lambda f: time.strftime("%H:%M:%S", time.localtime(t0 + f / fps)) + f".{int((f / fps % 1) * 10)}" if t0 else f"{f / fps:.1f}"
    with open(out / "events.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["no", "frame", "t", "op", "decision", "reason", "n_crops", "chain"])
        for e in cnt.events:
            w.writerow([e["no"], e["frame"], ts(e["frame"]), e["op"], e.get("decision"), e.get("reason"), e.get("n_crops"),
                        " ".join(map(str, chains.get(e["no"], {}).get("chain", [])))])
    with open(out / "tracks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "tid", "piece", "x1", "y1", "x2", "y2", "conf"]); w.writerows(tracks)
    (out / "chains.json").write_text(json.dumps(chains), encoding="utf-8")
    print("events", len(cnt.events), {op: sum(e["op"] == op for e in cnt.events) for op in ("load", "unload")}, flush=True)


if __name__ == "__main__":
    main()

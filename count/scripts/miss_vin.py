"""COUNT 미검출 후보 ① — VIN 판독은 있는데 그 시각 COUNT 통과가 없는 차.

VIN 카메라 판독(현장 detections.db)을 통과 단위로 묶고(같은 코드 10초 안 = 한 통과, 5초 안 1~2자리 다른 코드 = 같은 라벨),
카메라 방향(선적/하역)과 시차로 기준선 통과 시각을 추정해, 현장 COUNT 이벤트(방향·종류 무관, 각 방향 시차 적용)가 ±TOL 초 안에 없으면 후보.
입력: data/REVIEW/sel.json (구간별 현장 이벤트), data/NVR/meta_src/{cdump,vdump}.json
출력: data/COUNT/miss/vin_<w>.csv
사용: miss_vin.py w1 w4 [--tol 4]
"""
import argparse, csv, json
from collections import Counter
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("wins", nargs="+"); ap.add_argument("--tol", type=float, default=4.0); a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "data/NVR/meta_src"; OUT = ROOT / "data/COUNT/miss"; OUT.mkdir(parents=True, exist_ok=True)
LAYOUTS = {"left": ({"cam1": "load", "cam2": "load", "cam3": "unload", "cam4": "unload"}, {"load": 0.4, "unload": -0.65}),
           "right": ({"cam1": "unload", "cam2": "unload", "cam3": "load", "cam4": "load"}, {"load": 0.6, "unload": -1.25})}
ts = lambda s: datetime.strptime(s[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").timestamp()
hms = lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S")


def yard_layout(line_json):
    try:
        s = json.loads(line_json); (ax, ay), (bx, by) = s["line"]; yard = 1 if s["yard_side"] >= 0 else -1
    except Exception:
        return "left"
    return "left" if -(by - ay) * yard < 0 else "right"


S = json.load(open(ROOT / "data/REVIEW/sel.json", encoding="utf8"))
C = json.load(open(SRC / "cdump.json", encoding="utf8")); V = json.load(open(SRC / "vdump.json", encoding="utf8"))
runs = sorted(C["runs"], key=lambda r: r["started_at"])
for r in runs: r["t0"] = ts(r["started_at"]); r["layout"] = yard_layout(r["line_json"])
run_at = lambda t: next((r for r in reversed(runs) if r["t0"] <= t), runs[0])
ham = lambda x, y: len(x) == len(y) and sum(i != j for i, j in zip(x, y)) <= 2

for w in a.wins:
    ev = sorted((e for e in S["events"] if e["w"] == w), key=lambda e: e["crossed_ts"])
    t_lo, t_hi = ev[0]["crossed_ts"], ev[-1]["crossed_ts"]; day = ev[0]["crossed_at"][:10]
    # 통과 묶기
    passes, op = [], {}
    for v in sorted((v for v in V if v["ts"][:10] == day), key=lambda v: v["ts_epoch"]):
        c = op.get(v["barcode"])
        if c is None or v["ts_epoch"] - c["last"] > 10:
            m = next((q for q in passes[-15:] if v["ts_epoch"] - q["t"] < 5 and ham(v["barcode"], q["code"])), None)
            if m: op[v["barcode"]] = c = m
            else: c = op[v["barcode"]] = {"code": v["barcode"], "t": v["ts_epoch"], "last": v["ts_epoch"], "rows": []}; passes.append(c)
        c["last"] = v["ts_epoch"]; c["rows"].append(v)
    npass = Counter(p["code"] for p in passes)
    keep = []
    for p in passes:
        if not (t_lo - 5 <= p["t"] <= t_hi + 5) or p["last"] - p["t"] > 120: continue    # 구간 밖 / 서 있는 차
        side_of, lag = LAYOUTS[run_at(p["t"])["layout"]]
        cam = Counter(r["camera"] for r in p["rows"]).most_common(1)[0][0]
        if cam in side_of: keep.append((p, cam, side_of[cam], lag))
    # 1:1 짝 (가까운 순). 반대편 카메라가 읽는 경우가 많아 방향 무관, 각 이벤트 방향의 시차 적용
    cand = sorted((abs(e["crossed_ts"] - (p["t"] + lag[e["direction"]])), i, e["id"])
                  for i, (p, cam, d, lag) in enumerate(keep) for e in ev if abs(e["crossed_ts"] - p["t"]) < a.tol + 2)
    mp, me = set(), set()
    for dt, i, eid in cand:
        if dt > a.tol or i in mp or eid in me: continue
        mp.add(i); me.add(eid)
    rows = []
    for i, (p, cam, d, lag) in enumerate(keep):
        if i in mp: continue
        tc = p["t"] + lag[d]; anyd = min(ev, key=lambda e: abs(e["crossed_ts"] - tc))
        rows.append({"t_cross": f"{tc:.1f}", "hms": hms(tc), "dir": d, "code": p["code"], "cam": cam, "reads": len(p["rows"]),
                     "safety": int(npass[p["code"]] >= 5),
                     "near_any": f"E{anyd['id']} {anyd['direction']} {anyd['vehicle_class']} {anyd['crossed_ts'] - tc:+.1f}s"
                                 + (" (짝 있음)" if anyd["id"] in me else " (짝 없음)")})
    with open(OUT / f"vin_{w}.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["t_cross"]); wr.writeheader(); wr.writerows(rows)
    n = len(keep)
    print(w, day, "판독 통과", n, "후보", len(rows), Counter((r["dir"], r["safety"]) for r in rows))

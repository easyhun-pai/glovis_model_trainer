"""보고서용 VIN 검수 페이지 데이터 (6개 시험 구간: 유효화물 + 12/11·12/12 세이프티카).

차량마다 사전 라벨: ok 정답 판독 / misread 오독 / decode 디코딩 실패(bbox 있음) / nobox bbox 미검출 / na 판단 불가(영상 없음)
  판독 = 현장 detections.db, 차량과는 방향 카메라 · 시차 보정 ±2.5 s 1:1 (가장 가까운 통과).
  정답 = 글로비스 선박별 VIN 리스트 (현대 8자리 라벨은 리스트가 17자리 VIN 이라 대조 불가 → 판독되면 ok).
  bbox = vin_sight_parts.py 결과 (현장 모델, conf ≥ 0.25), 판독 시각(없으면 통과 − 시차) ±2.5 s.
사진: NVR VIN 카메라 4K, 가장 확신 높은 bbox 시각 프레임에서 라벨 근처 1280x720 → 640x360, 검출 박스 초록(≥0.25)/주황.
입력: data/REVIEW/sel.json, data/NVR/meta_src (cdump·vdump·sight·durations·lux·plug), 글로비스 리스트
출력: data/REVIEW/vin_page/{items.json, a/###.jpg}
사용: build_rv_vin.py [--only w1,w2]
"""
import argparse, bisect, csv, glob, json, math, re, subprocess, statistics as st
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "data/REVIEW"; SRC = ROOT / "data/NVR/meta_src"; NVR = ROOT / "data/NVR"
OUT = R / "vin_page"; (OUT / "a").mkdir(parents=True, exist_ok=True)
TW, TH, COLS, ROWS = 640, 360, 6, 5
CW, CH = 1280, 720            # 4K 에서 자를 크기 (→ 640x360)
WIN_S, CONF, GAP = 2.5, 0.25, 10.0
LAYOUTS = {"left": ({"cam1": "load", "cam2": "load", "cam3": "unload", "cam4": "unload"}, {"load": 0.4, "unload": -0.65}),
           "right": ({"cam1": "unload", "cam2": "unload", "cam3": "load", "cam4": "load"}, {"load": 0.6, "unload": -1.25})}
# 구간: (이름, 대상(cargo/exclude), 방향, 브랜드, 정답 리스트 대조 가능)
WIN = {"w1": ("12/8 현대 하역", "cargo", "unload", "현대", False), "w2": ("12/9 테슬라 하역", "cargo", "unload", "테슬라", True),
       "w3": ("12/11 세이프티카", "exclude", None, None, False), "w4": ("12/12 세이프티카", "exclude", None, None, False),
       "w5": ("12/14 현대 선적", "cargo", "load", "현대", True), "w6": ("12/15 기아 하역", "cargo", "unload", "기아", True)}
LANE = {"yolo": "YOLO", "kia": "후처리(2차 해독기)", "count": "COUNT 재검사", "fullframe": "풀프레임", None: "레인 기록 전", "None": "레인 기록 전"}
VALID = re.compile(r"[0-9A-Z]{3,4} ?\d{6}|\d{8,10}|[0-9A-HJ-NPR-Z]{17}")
ts = lambda s: datetime.strptime(s[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").timestamp()
hms = lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S")


def brand_of(code):
    c = code.replace(" ", "")
    if c.startswith(("LRW", "5YJ", "7SA", "XP7")): return "테슬라"
    if c.isdigit(): return "현대"
    if c[:3] in ("KNA", "KND", "KNC"): return "기아"
    if re.fullmatch(r"[0-9A-Z]{3,4}\d{6}", c): return "기아"
    return "기타"


def yard_layout(line_json):
    try:
        s = json.loads(line_json); (ax, ay), (bx, by) = s["line"]; yard = 1 if s["yard_side"] >= 0 else -1
    except Exception:
        return "left"
    across = -(by - ay) * yard
    return "left" if across < 0 else "right"


S = json.load(open(R / "sel.json", encoding="utf8")); C = json.load(open(SRC / "cdump.json", encoding="utf8"))
V = json.load(open(SRC / "vdump.json", encoding="utf8"))
runs = sorted(C["runs"], key=lambda r: r["started_at"])
for r in runs: r["t0"] = ts(r["started_at"]); r["layout"] = yard_layout(r["line_json"])
run_at = lambda t: next((r for r in reversed(runs) if r["t0"] <= t), runs[0])
GL = set()
for f in glob.glob(str(ROOT / "docs/26_12_VIN_실제물량_정답파일/선박별 빈 리스트/선박별 빈 리스트/*.xls")):
    df = pd.read_excel(f, header=1); GL |= {str(x).replace(" ", "") for x in df["VIN NO"].dropna()}
# 세이프티 코드: 그날 5번 이상 통과
P = defaultdict(list); op = {}
for v in V:
    k = v["barcode"]; c = op.get(k)
    if c is None or v["ts_epoch"] - c["last"] > GAP:
        c = op[k] = {"code": k, "t": v["ts_epoch"], "last": v["ts_epoch"], "rows": []}; P[v["ts"][:10]].append(c)
    c["last"] = v["ts_epoch"]; c["rows"].append(v)
npass = Counter((d, p["code"]) for d, ps in P.items() for p in ps)
# 조도 · 조명
lux = {}
for f in sorted((SRC / "lux").glob("*.csv")):
    for row in csv.DictReader(l.replace("\0", "") for l in open(f, encoding="utf8", errors="replace")):
        try:
            if row["lux_avg"] and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", row["time"] or ""): lux[row["time"]] = float(row["lux_avg"])
        except (TypeError, ValueError): pass
plug = sorted((ts(m.group(1)), m.group(2)) for m in (re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\S*\s.*lights (on|off)", l)
                                                     for l in open(SRC / "plug.log", encoding="utf8", errors="replace")) if m)
light_at = lambda t: (lambda i: plug[i - 1][1] if i else "기록 없음")(bisect.bisect_right([p[0] for p in plug], t))
# 영상 조각 (자막 기준 시작 시각 캐시)
durs = json.loads((SRC / "durations.json").read_text())
parts = defaultdict(list)   # (날짜, cam) -> [(t0, t1, path)]
for k, val in durs.items():
    if not k.endswith("|v2"): continue
    d, s0, s1 = val; p = Path(k.split("|")[0]); m = re.search(r"(26\d{4})(_\w+)?[\\/](cam\d)[\\/]part_(\d{6})", str(p))
    if not m or not d: continue
    day = "20" + m.group(1)[:2] + "-" + m.group(1)[2:4] + "-" + m.group(1)[4:6]
    t0 = s0 or datetime.strptime(day + m.group(4), "%Y-%m-%d%H%M%S").timestamp()
    parts[(day, m.group(3))].append((t0, t0 + d, ROOT / p if not p.is_absolute() else p))
for k in parts: parts[k].sort()
sight = defaultdict(list)
for (day, cam), ps in parts.items():
    for t0, t1, p in ps:
        f = SRC / "sight" / p.parent.parent.name / cam / (p.stem + ".csv")
        if f.exists():
            for row in csv.DictReader(open(f)):
                sight[(day, cam)].append((t0 + float(row["t"]), float(row["conf"]), *(int(row[x]) for x in ("x1", "y1", "x2", "y2"))))
for k in sight: sight[k].sort()
sT = {k: [x[0] for x in v] for k, v in sight.items()}
# 날짜별 NVR 오프셋 (현장 판독 ↔ 영상 검출)
offset = {}
for day in sorted({d for d, _ in sight}):
    h = Counter()
    for v in V:
        if v["ts"][:10] != day or (day, v["camera"]) not in sight: continue
        s, T = sight[(day, v["camera"])], sT[(day, v["camera"])]
        for i in range(bisect.bisect_left(T, v["ts_epoch"] - 100), bisect.bisect_right(T, v["ts_epoch"] + 500)):
            if s[i][1] >= CONF: h[round((T[i] - v["ts_epoch"]) * 2) / 2] += 1
    if h:
        sm = {b: sum(h.get(b + d / 2, 0) for d in (-1, 0, 1)) for b in h}; b = max(sm, key=sm.get)
        if sm[b] >= 15 and sm[b] >= 4 * st.median(sm.values()): offset[day] = b
print("오프셋", offset)
cammed = {k: (st.median((x[2] + x[4]) / 2 for x in v if x[1] >= CONF), st.median((x[3] + x[5]) / 2 for x in v if x[1] >= CONF))
          for k, v in sight.items() if sum(x[1] >= CONF for x in v) > 20}

only = set(a.only.split(",")) if a.only else set(WIN)
items = []
for w, (name, kind, dirn, brand, check) in WIN.items():
    if w not in only: continue
    evs = sorted([e for e in S["events"] if e["w"] == w and (e["vehicle_class"] == kind) and (dirn is None or e["direction"] == dirn)],
                 key=lambda e: e["crossed_ts"])
    day = evs[0]["crossed_at"][:10]; off = offset.get(day)
    used = set()
    # 1:1 짝: 통과(코드)마다 가장 가까운 차량
    cand = []
    # 오독 합치기: 5초 안에 먼저 본 코드와 길이 같고 1~2자리만 다르면 같은 라벨 (읽힌 횟수 많은 코드를 대표로)
    ham = lambda x, y: len(x) == len(y) and sum(i != j for i, j in zip(x, y)) <= 2
    lab = []
    for p in sorted(P.get(day, []), key=lambda p: p["t"]):
        if not VALID.fullmatch(p["code"]) or p["last"] - p["t"] > 120: continue
        m = next((q for q in lab[-15:] if p["t"] - q["t"] < 5 and ham(p["code"], q["code"])), None)
        if m:
            m["rows"] += p["rows"]; m["alias"].add(p["code"])
            if sum(r["barcode"] == p["code"] for r in m["rows"]) > sum(r["barcode"] == m["code"] for r in m["rows"]): m["code"] = p["code"]
        else: lab.append({**p, "rows": list(p["rows"]), "alias": set()})
    for p in lab:
        side_of, lag = LAYOUTS[run_at(p["t"])["layout"]]
        sd = {side_of.get(r["camera"]) for r in p["rows"]} - {None}
        for e in evs:
            if kind == "cargo" or e["direction"] in sd:   # 화물 구간은 반대쪽 카메라 판독도 인정(세이프티 코드는 뺌)
                dt = abs(p["t"] + lag[e["direction"]] - e["crossed_ts"])
                if dt <= WIN_S: cand.append((dt, id(p), e["id"], p))
    match = {}
    for dt, pid, eid, p in sorted(cand, key=lambda x: x[0]):
        if pid in used or eid in match: continue
        if kind == "exclude" and npass[(day, p["code"])] < 5: continue        # 세이프티 구간: 세이프티 코드만
        if kind == "cargo" and npass[(day, p["code"])] >= 5: continue        # 화물 구간: 세이프티 코드 빼기
        used.add(pid); match[eid] = p
    for e in evs:
        side_of, lag = LAYOUTS[run_at(e["crossed_ts"])["layout"]]
        cams = [c for c, sd in side_of.items() if sd == e["direction"]]
        p = match.get(e["id"]); t_read = p["t"] if p else e["crossed_ts"] - lag[e["direction"]]
        # bbox
        best = None; have = False
        if off is not None:
            for cam in cams:
                if not any(t0 <= t_read + off <= t1 for t0, t1, _ in parts.get((day, cam), [])) or (day, cam) not in sight: continue
                have = True; s, T = sight[(day, cam)], sT[(day, cam)]
                for x in s[bisect.bisect_left(T, t_read + off - WIN_S):bisect.bisect_right(T, t_read + off + WIN_S)]:
                    if best is None or x[1] > best[1]: best = (cam, *x[1:], x[0])   # (cam, conf, x1, y1, x2, y2, NVR t)
        code = p["code"] if p else ""
        inl = (code.replace(" ", "") in GL) if (p and check) else None
        if p: pre = "misread" if inl is False else "ok"
        elif not have: pre = "na"
        elif best and best[1] >= CONF: pre = "decode"
        else: pre = "nobox"
        rcam = p["rows"][0]["camera"] if p else None
        cam = rcam if (rcam and have) else (best[0] if best else (cams[0] if have else None))
        lanes = sorted({str(r["lane"]) for r in p["rows"]}) if p else []
        why = []
        if p:
            why.append(f"판독 {code} · {rcam} {len(p['rows'])}회 · {LANE.get(p['rows'][0]['lane'], p['rows'][0]['lane'])}")
            if p["rows"][0]["decode_ms"] is not None: why.append(f"해독 {p['rows'][0]['decode_ms']:.0f} ms")
            why.append("정답 리스트 일치" if inl else ("정답 리스트에 없음" if inl is False else "정답 대조 불가(8자리 라벨)" if kind == "cargo" else "세이프티 코드"))
        else: why.append("판독 없음")
        if best: why.append(f"bbox {best[0]} conf {best[1]:.2f}")
        elif have: why.append("bbox 없음")
        else: why.append("VIN 영상 없음")
        lx = lux.get(datetime.fromtimestamp(e["crossed_ts"]).strftime("%Y-%m-%d %H:%M"))
        ex = p["rows"][0] if p else None
        items.append({"id": e["id"], "v": w, "g": pre, "p": pre, "t": e["crossed_at"][11:21], "d": e["direction"],
                      "code": code, "maker": brand or (brand_of(code) if code else "세이프티(미상)"), "inlist": inl,
                      "lane": lanes, "why": " · ".join(why),
                      "env": f"조도 {lx:.0f} lx · 조명 {light_at(e['crossed_ts'])}" + (f" · 노출 {ex['exposure']:.0f} µs 게인 {ex['gain']:.1f}" if ex and ex["exposure"] else "") if lx is not None else f"조명 {light_at(e['crossed_ts'])}",
                      "_cam": cam, "_tn": (t_read + off) if (off is not None and cam) else None, "_day": day,
                      "_box": best, "_shot": R / "small" / Path(e["screenshot_path"]).name})
print(Counter((i["v"], i["p"]) for i in items))


def part_at(day, cam, tn):
    for t0, t1, p in parts.get((day, cam), []):
        if t0 <= tn <= t1: return t0, p
    return None, None


def photo(it):
    """차량 한 장 (BGR 640x360): 가장 확신 높은 bbox 시각(없으면 판독/통과 시각) 프레임에서 라벨 근처를 잘라 검출 박스를 그림."""
    if it["_tn"] is None: return None
    bx = it["_box"]; cam, tn = (bx[0], bx[6]) if bx else (it["_cam"], it["_tn"])
    t0, p = part_at(it["_day"], cam, tn)
    if p is None: return None
    k = (it["_day"], cam); sx = 4096 / 1280
    if bx: cx, cy = (bx[2] + bx[4]) / 2 * sx, (bx[3] + bx[5]) / 2 * sx
    elif k in cammed: cx, cy = cammed[k][0] * sx, cammed[k][1] * sx
    else: cx, cy = 2048, 1080
    x = int(min(max(cx - CW / 2, 0), 4096 - CW)) // 2 * 2; y = int(min(max(cy - CH / 2, 0), 2160 - CH)) // 2 * 2
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, tn - t0):.2f}", "-i", str(p), "-frames:v", "1", "-an",
           "-vf", f"crop={CW}:{CH}:{x}:{y},scale={TW}:{TH}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    if len(raw) < TW * TH * 3: return None
    f = np.frombuffer(raw[:TW * TH * 3], np.uint8).reshape(TH, TW, 3).copy()
    sc = TW / CW
    s_, T = sight.get(k, []), sT.get(k, [])
    for b in s_[bisect.bisect_left(T, tn - 0.11):bisect.bisect_right(T, tn + 0.11)]:
        if b[1] < 0.1: continue
        p1 = (int((b[2] * sx - x) * sc), int((b[3] * sx - y) * sc)); p2 = (int((b[4] * sx - x) * sc), int((b[5] * sx - y) * sc))
        col = (60, 220, 60) if b[1] >= CONF else (0, 200, 255)
        cv2.rectangle(f, p1, p2, col, 2); cv2.putText(f, f"{b[1]:.2f}", (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return f


def fit(im):
    t = np.full((TH, TW, 3), 16, np.uint8)
    if im is None: return t
    s = min(TW / im.shape[1], TH / im.shape[0]); q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y, x = (TH - q.shape[0]) // 2, (TW - q.shape[1]) // 2; t[y:y + q.shape[0], x:x + q.shape[1]] = q; return t


# 사진 (영상 없는 차는 COUNT 스크린샷)
from concurrent.futures import ThreadPoolExecutor
items.sort(key=lambda i: (i["v"], i["t"]))
N = COLS * ROWS; thumbs = {}
PH = OUT / "_ph"; PH.mkdir(exist_ok=True)
def one(it):
    f = PH / f"{it['id']}.jpg"
    if not f.exists():
        im = photo(it)
        if im is not None: cv2.imwrite(str(f), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return it, (cv2.imread(str(f)) if f.exists() else None)
with ThreadPoolExecutor(4) as ex:
    for n, (it, im) in enumerate(ex.map(one, items)):
        it["ph"] = im is not None
        if im is not None: thumbs[id(it)] = im
        if n % 200 == 0: print("photo", n, len(items), flush=True)
for a0 in range(0, len(items), N):
    sheet = np.zeros((TH * ROWS, TW * COLS, 3), np.uint8)
    for i, it in enumerate(items[a0:a0 + N]):
        it["a"], it["i"] = a0 // N, i
        im = thumbs.get(id(it))
        if im is None: im = cv2.imread(str(it["_shot"])) if it["_shot"].exists() else None
        sheet[(i // COLS) * TH:(i // COLS + 1) * TH, (i % COLS) * TW:(i % COLS + 1) * TW] = fit(im)
    cv2.imwrite(str(OUT / "a" / f"{a0 // N:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 72])
for it in items:
    for k in [k for k in it if k.startswith("_")]: it.pop(k)
win = {w: {"name": v[0], "kind": v[1], "chk": v[4]} for w, v in WIN.items() if w in only}
json.dump({"items": items, "grid": [COLS, ROWS], "win": win, "lanes": {str(k): v for k, v in LANE.items()}, "offset": offset},
          open(OUT / "items.json", "w", encoding="utf8"), ensure_ascii=False)
print("done", len(items), "photos", sum(i["ph"] for i in items))

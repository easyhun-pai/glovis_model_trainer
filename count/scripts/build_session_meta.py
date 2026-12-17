"""NVR 백업 영상 세션별 메타데이터 + 유효화물(COUNT 화물) 한 대씩 → 하나의 JSON.

세션 = 날짜 폴더 안 cam5(램프) 조각이 끊김 없이 이어진 구간.
  세션: 영상(카메라별 파일·범위·경로), COUNT(run·선·대수), VIN(인식률 방향별·브랜드별, 노출·게인·조도·조명)
  화물: 시각·번호·방향 / COUNT 판정 근거·처리 시간 / 라벨 bbox 검출(NVR 영상 오프라인) / VIN 해독 여부·방법·처리 시간 /
        제조사 / VIN 코드 / 조도·조명·노출·게인
VIN ↔ COUNT: 현장 대시보드 CountSync 규칙 (코드별 통과 10 s 끊김, 카메라 쪽 방향 차량만, 시차 보정 ±1 s 가장 가까운 차량,
120 s 넘게 서 있던 코드 제외). 화물·제외 모두 후보 → 세이프티카 판독은 제외 차량에 붙음.
bbox: vin_sight_parts.py 결과(현장 모델 vin261209_dark, imgsz 640). 화물 통과 시각을 VIN 판독 시각으로 옮긴 뒤(시차) NVR 시각으로
(+날짜별 오프셋, 현장 판독 ↔ 영상 검출로 맞춤) ±1.5 s 안 방향 카메라 검출 최고 conf. 현장 기준 conf 0.25 이상이면 검출.
브랜드: 라벨 형식 추정 — CODE39 'XXX 123456' 기아, I25 숫자 현대(제네시스 포함), 17자 VIN 은 WMI. model 칸 차종 우선.
사용: build_session_meta.py <meta_src 폴더> <NVR 루트> <out.json>
  meta_src: cdump.json(count.db) vdump.json(detections.db) lux/*.csv(조도 1분) plug.log(조명 스위치 journal) sight/(bbox)
"""
import argparse, json, math, re, subprocess, bisect, csv, statistics as st
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("nvr"); ap.add_argument("out")
ap.add_argument("--nvr-offset", type=float, default=212.8, help="맞추기 실패 시 쓰는 NVR 시계 − 실제 시각 (초, 12/14 실측)")
ap.add_argument("--box-win", type=float, default=2.5)
ap.add_argument("--gap", type=float, default=60, help="cam5 조각 사이 이 이상 비면 새 세션 (초)")
a = ap.parse_args()
SRC = Path(a.src)

LAYOUTS = {"left": ({"cam1": "load", "cam2": "load", "cam3": "unload", "cam4": "unload"}, {"load": 0.4, "unload": -0.65}),
           "right": ({"cam1": "unload", "cam2": "unload", "cam3": "load", "cam4": "load"}, {"load": 0.6, "unload": -1.25})}
WINDOW, GAP, STANDING, BOX_WIN, BOX_CONF = 1.0, 10.0, 120.0, a.box_win, 0.25
KO = {"load": "선적", "unload": "하역", "cargo": "화물", "exclude": "제외"}
LANE_KO = {"yolo": "YOLO 박스 → 기본 해독", "kia": "YOLO 박스 → 2차 해독기(후처리·느린 판독, kia_lane)",
           "count": "COUNT 통과 때 버퍼 프레임 재검사(낮은 conf)", "fullframe": "전체 프레임 해독(YOLO 없이)",
           None: "레인 기록 전(12/8 이전) — 방법 미상"}
VALID = re.compile(r"[0-9A-Z]{3,4} ?\d{6}|\d{8,10}|[0-9A-HJ-NPR-Z]{17}")
MODEL_BRAND = [("테슬라", "테슬라"), ("그랜저", "현대"), ("아이오닉", "현대"), ("SANTAFE", "현대"), ("싼타페", "현대"),
               ("코나", "현대"), ("포터", "현대"), ("쏠라리스", "현대"), ("제네시스", "현대"),
               ("EV", "기아"), ("스포티지", "기아"), ("쏘렌토", "기아")]


def brand_of(code, sym, model):
    for k, b in MODEL_BRAND:
        if model and k in model: return b
    c = code.replace(" ", "")
    if len(c) == 17:
        if c[:3] in ("LRW", "5YJ", "7SA", "XP7", "7G2"): return "테슬라"
        if c[:3] in ("KNA", "KND", "KNC", "KNE"): return "기아"
        if c[:3] in ("KMH", "KMF", "KM8", "KMJ", "KMT"): return "현대"
        return "기타"
    if sym == "I25" or c.isdigit(): return "현대"
    if sym == "CODE39": return "기아"
    return "기타"


def yard_layout(line_json):
    try:
        s = json.loads(line_json); (ax, ay), (bx, by) = s["line"]; yard = 1 if s["yard_side"] >= 0 else -1
    except Exception:
        return None
    across = -(by - ay) * yard
    if abs(across) < 0.2 * math.hypot(bx - ax, by - ay): return None
    return "left" if across < 0 else "right"


def ts(s): return datetime.strptime(s[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S").timestamp()
def hms(t): return datetime.fromtimestamp(t).strftime("%H:%M:%S")
def r1(x, n=1): return None if x is None else round(x, n)
DUR_CACHE = SRC / "durations.json"
durs = json.loads(DUR_CACHE.read_text()) if DUR_CACHE.exists() else {}
def dur(p):
    """(길이 s, 자막 기준 NVR 시작 epoch, 자막 끝 epoch). 자막 = NVR 이 초마다 박은 시각."""
    k = f"{p}|{p.stat().st_size}|v2"
    if k not in durs:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                           capture_output=True, text=True)
        try: d = float(r.stdout.strip())
        except ValueError: d = None
        sub = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-map", "0:s:0", "-f", "srt", "-"], capture_output=True,
                             text=True, encoding="utf8", errors="replace").stdout
        cues = re.findall(r"(\d\d):(\d\d):(\d\d),(\d{3}) -->[^\n]*\n(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", sub)
        def ep(c): return ts(c[4]) - (int(c[0]) * 3600 + int(c[1]) * 60 + int(c[2]) + int(c[3]) / 1000)
        # 시작: 첫 자막 몇 개 중앙값(첫 칸은 반초 어긋남), 끝: 마지막 자막 시각 + 1
        st0 = st.median([ep(c) for c in cues[1:6]]) if len(cues) > 6 else (ep(cues[0]) if cues else None)
        durs[k] = [d, st0, ts(cues[-1][4]) + 1 if cues else None]
    return durs[k]


C = json.load(open(SRC / "cdump.json", encoding="utf8")); V = json.load(open(SRC / "vdump.json", encoding="utf8"))
for v in V: v["cam"] = v["camera"]

# ---- COUNT run (끝 시각 없으면 같은 날 다음 run 시작까지, 마지막이면 그날 마지막 이벤트까지) ----
events = sorted(C["events"], key=lambda e: e["crossed_ts"])
last_ev = {}
for e in events: last_ev[e["run_id"]] = e["crossed_ts"]
runs = sorted(C["runs"], key=lambda r: r["started_at"])
for r in runs: r["t0"] = ts(r["started_at"]); r["layout"] = yard_layout(r["line_json"]) or "left"
for i, r in enumerate(runs):
    if r["ended_at"]: r["t1"] = ts(r["ended_at"]); continue
    nxt = runs[i + 1] if i + 1 < len(runs) else None
    r["t1"] = nxt["t0"] if nxt and nxt["started_at"][:10] == r["started_at"][:10] else last_ev.get(r["run_id"], r["t0"])
def run_at(t): return next((r for r in reversed(runs) if r["t0"] <= t), None)
day_no = {}
_by = defaultdict(list)
for e in C["events"]: _by[e["crossed_at"][:10]].append(e)
for d, es in _by.items():
    for n, e in enumerate(sorted(es, key=lambda e: e["id"]), 1): day_no[e["id"]] = n

# ---- 조도(1분 로그) · 조명(스위치 기록) ----
lux = {}
for f in sorted((SRC / "lux").glob("*.csv")):
    for row in csv.DictReader(line.replace("\0", "") for line in open(f, encoding="utf8", errors="replace")):
        try:
            if row["lux_avg"] and re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", row["time"] or ""): lux[row["time"]] = float(row["lux_avg"])
        except (ValueError, TypeError): pass
LUX_T = {m: ts(m + ":00") for m in lux}
def lux_at(t): return lux.get(datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M"))
plug = []
if (SRC / "plug.log").exists():
    for line in open(SRC / "plug.log", encoding="utf8", errors="replace"):
        m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\S*\s.*lights (on|off)", line)
        if m: plug.append((ts(m.group(1)), m.group(2)))
plug.sort(); PLUG_T = [p[0] for p in plug]
def light_at(t):
    i = bisect.bisect_right(PLUG_T, t)
    return plug[i - 1][1] if i else "기록 없음"

# ---- VIN ↔ COUNT (날짜별, CountSync 규칙) ----
vin_of = defaultdict(list)
by_day = defaultdict(list)
for row in V: by_day[row["ts"][:10]].append(row)
ev_day = defaultdict(list)
for e in events: ev_day[e["crossed_at"][:10]].append(e)
for day, rows in by_day.items():
    evs = ev_day.get(day, []); passes, open_ = [], {}
    for row in rows:
        cur = open_.get(row["barcode"])
        if cur is None or row["ts_epoch"] - cur["last"] > GAP:
            cur = open_[row["barcode"]] = {"first": row, "last": row["ts_epoch"], "rows": []}; passes.append(cur)
        cur["last"] = row["ts_epoch"]; cur["rows"].append(row)
    for p in passes:
        f = p["first"]
        if p["last"] - f["ts_epoch"] > STANDING or not VALID.fullmatch(f["barcode"]): continue
        r = run_at(f["ts_epoch"]); side_of, lag_of = LAYOUTS[r["layout"] if r else "left"]
        side = side_of.get(f["cam"])
        if side is None: continue
        cand = [e for e in evs if e["direction"] == side]; tt = [e["crossed_ts"] for e in cand]
        target = f["ts_epoch"] + lag_of[side]; best = None
        for i in range(bisect.bisect_left(tt, target - WINDOW), len(tt)):
            if tt[i] > target + WINDOW: break
            if best is None or abs(tt[i] - target) < abs(best["crossed_ts"] - target): best = cand[i]
        if best is None: continue
        vin_of[best["id"]].append({"code": f["barcode"], "symbology": f["symbology"], "maker_code": f["maker_code"],
                                   "model": f["model"], "brand": brand_of(f["barcode"], f["symbology"], f["model"]),
                                   "cams": sorted({x["cam"] for x in p["rows"]}), "lanes": sorted({str(x["lane"]) for x in p["rows"]}),
                                   "first_lane": f["lane"], "reads": len(p["rows"]),
                                   "read_minus_cross_s": round(f["ts_epoch"] - best["crossed_ts"], 2),
                                   "decode_ms": r1(f["decode_ms"]), "lux_at_read": f["lux"], "exposure_us": f["exposure"],
                                   "gain": f["gain"], "image": f["image_path"]})

# ---- 영상 조각 ----
root = Path(a.nvr)
folders = {}
for dd in sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"26\d{4}(_\w+)?", p.name)):
    day = "20" + dd.name[:2] + "-" + dd.name[2:4] + "-" + dd.name[4:6]; cams = {}
    for cd in sorted(dd.glob("cam*")):
        fs = []
        for f in sorted(cd.glob("part_*.mp4")):
            d, s0, s1 = dur(f)
            t0 = s0 if s0 else datetime.strptime(day + f.stem[5:11], "%Y-%m-%d%H%M%S").timestamp()
            inner = round(s1 - t0 - d) if s0 and s1 and d else 0   # 자막 시각 범위가 길이보다 길면 조각 안에서 끊김
            fs.append({"f": f, "t0": t0, "t1": t0 + (d or 0) + max(0, inner), "dur": d, "size": f.stat().st_size,
                       "inner_gap": inner if inner > 5 else 0})
        if fs: cams[cd.name] = fs
    folders[dd.name] = (day, cams)
DUR_CACHE.write_text(json.dumps(durs))

# ---- bbox (오프라인 검출) + 날짜별 NVR 오프셋 ----
sight = defaultdict(list)   # (날짜, cam) -> [(nvr t, conf)]
for name, (day, cams) in folders.items():
    for cam in ("cam1", "cam2", "cam3", "cam4"):
        for x in cams.get(cam, []):
            f = SRC / "sight" / name / cam / (x["f"].stem + ".csv")
            if not f.exists(): continue
            for row in csv.DictReader(open(f)):
                sight[(day, cam)].append((x["t0"] + float(row["t"]), float(row["conf"])))
for k in sight: sight[k].sort()
offset = {}
for day in sorted({d for d, _ in sight}):
    h = Counter()
    for v in by_day.get(day, []):
        s = sight.get((day, v["cam"]))
        if not s: continue
        T = [x[0] for x in s]
        for i in range(bisect.bisect_left(T, v["ts_epoch"] - 100), bisect.bisect_right(T, v["ts_epoch"] + 500)):
            if s[i][1] >= BOX_CONF: h[round((T[i] - v["ts_epoch"]) * 2) / 2] += 1
    if h:
        sm = {b: sum(h.get(b + d / 2, 0) for d in (-1, 0, 1)) for b in h}
        b = max(sm, key=sm.get); base = st.median(sm.values())
        if sm[b] >= 15 and sm[b] >= 4 * base: offset[day] = {"s": b, "근거": f"현장 판독 ↔ 영상 검출 정렬 {sm[b]}쌍"}
    offset.setdefault(day, {"s": a.nvr_offset, "근거": "맞추기 실패 — 12/14 실측값 사용"})
covered = defaultdict(list)   # (날짜, cam) -> [(t0, t1)] 검출 돌린 조각
for name, (day, cams) in folders.items():
    for cam, fs in cams.items():
        for x in fs:
            if (SRC / "sight" / name / cam / (x["f"].stem + ".csv")).exists(): covered[(day, cam)].append((x["t0"], x["t1"]))


def box_at(day, side_cams, t_read):
    """t_read: 그 차의 VIN 판독이 나왔을(나왔을 법한) 실제 시각."""
    off = offset.get(day, {"s": a.nvr_offset})["s"]; tn = t_read + off; best, have = None, False
    for cam in side_cams:
        if not any(t0 <= tn <= t1 for t0, t1 in covered.get((day, cam), [])): continue
        have = True; s = sight[(day, cam)]; T = [x[0] for x in s]
        hits = s[bisect.bisect_left(T, tn - BOX_WIN):bisect.bisect_right(T, tn + BOX_WIN)]
        if hits:
            c = max(h[1] for h in hits); n = sum(h[1] >= BOX_CONF for h in hits)
            if best is None or c > best["max_conf"]: best = {"cam": cam, "max_conf": c, "frames_ge_0.25": n}
    if not have: return {"검출": None, "비고": "그 시각 VIN 영상 없음/미처리"}
    if best is None: return {"검출": False, "max_conf": 0.0}
    return {"검출": best["max_conf"] >= BOX_CONF, **best}


# ---- 세션 ----
sessions = []
for name, (day, cams) in folders.items():
    off = offset.get(day, {"s": a.nvr_offset})["s"]
    base = cams.get("cam5") or next(iter(cams.values()), []); groups = []
    for x in base:
        if groups and x["t0"] - groups[-1][-1]["t1"] <= a.gap: groups[-1].append(x)
        else: groups.append([x])
    for g in groups:
        n0, n1 = g[0]["t0"], g[-1]["t1"]; R0, R1 = n0 - off, n1 - off
        sid = f"{name[:6]}_{datetime.fromtimestamp(n0).strftime('%H%M')}"
        video = {}
        for cam, fs in cams.items():
            sel = [x for x in fs if x["t1"] > n0 and x["t0"] < n1]
            if not sel: continue
            holes = [round(sel[i + 1]["t0"] - sel[i]["t1"]) for i in range(len(sel) - 1) if sel[i + 1]["t0"] - sel[i]["t1"] > 5]
            video[cam] = {"files": len(sel), "GB": round(sum(x["size"] for x in sel) / 1e9, 2),
                          "nvr": [hms(sel[0]["t0"]), hms(sel[-1]["t1"])], "first": sel[0]["f"].name, "last": sel[-1]["f"].name,
                          "dir": "data/NVR/" + name + "/" + cam, **({"holes_s": holes} if holes else {}),
                          **({"조각안끊김_s": {x["f"].name: x["inner_gap"] for x in sel if x["inner_gap"]}} if any(x["inner_gap"] for x in sel) else {})}
        rs = [r for r in runs if r["t0"] < R1 and r["t1"] > R0]
        iv = sorted((max(R0, r["t0"]), min(R1, r["t1"])) for r in rs); cov, end = 0.0, R0
        for s0, s1 in iv:
            s0 = max(s0, end)
            if s1 > s0: cov += s1 - s0; end = s1
        evs = [e for e in events if R0 <= e["crossed_ts"] < R1]
        cnt = Counter((e["direction"], e["vehicle_class"]) for e in evs)
        count = {"runs": [{"run_id": r["run_id"], "from": r["started_at"][11:], "to": hms(r["t1"]), "app": r["app_version"],
                           "vehicle_model": r["vehicle_model"], "marks_model": r["marks_model"], "fps": r["fps"],
                           "line": json.loads(r["line_json"]).get("line") if r["line_json"] else None,
                           "배치": "평소(야드 왼쪽)" if r["layout"] == "left" else "반대(야드 오른쪽)"} for r in rs],
                 "가동률_pct": round(100 * cov / (R1 - R0), 1),
                 "선적_화물": cnt[("load", "cargo")], "하역_화물": cnt[("unload", "cargo")],
                 "선적_제외": cnt[("load", "exclude")], "하역_제외": cnt[("unload", "exclude")],
                 "화물_계": cnt[("load", "cargo")] + cnt[("unload", "cargo")],
                 "제외_계": cnt[("load", "exclude")] + cnt[("unload", "exclude")], "총": len(evs),
                 "판정지연_s_중앙": r1(st.median([e["latency_s"] for e in evs if e["latency_s"] is not None]), 2) if evs else None}
        # 화물 한 대씩
        cargo = []
        for e in evs:
            if e["vehicle_class"] != "cargo": continue
            r = run_at(e["crossed_ts"]); side_of, lag_of = LAYOUTS[r["layout"] if r else "left"]
            side_cams = [c for c, sd in side_of.items() if sd == e["direction"]]
            vs = sorted(vin_of.get(e["id"], []), key=lambda x: -x["reads"]); v0 = vs[0] if vs else None
            t_read = e["crossed_ts"] - lag_of[e["direction"]]
            near = [v for v in by_day.get(day, []) if v["cam"] in side_cams and abs(v["ts_epoch"] - t_read) < 300 and v["exposure"] is not None]
            near = min(near, key=lambda v: abs(v["ts_epoch"] - t_read)) if near else None
            cargo.append({"id": e["id"], "day_no": day_no.get(e["id"]), "시각": e["crossed_at"][11:23], "방향": KO[e["direction"]],
                          "COUNT": {"근거": e["reason"], "표식": [e["marks_plate"], e["marks_beacon"], e["marks_number"]],
                                    "크롭": e["n_crops"], "판정지연_s": e["latency_s"], "클립": e["clip_path"]},
                          "VIN카메라": side_cams,
                          "bbox": box_at(day, side_cams, v0 and (e["crossed_ts"] + v0["read_minus_cross_s"]) or t_read),
                          "VIN해독": bool(v0),
                          "해독방법": (LANE_KO.get(v0["first_lane"], v0["first_lane"]) if v0 else None),
                          "레인": v0["lanes"] if v0 else None,
                          "제조사": v0["brand"] if v0 else "미상", "VIN": v0["code"] if v0 else None,
                          "차종": v0["model"] if v0 else None, "maker_code": v0["maker_code"] if v0 else None,
                          "읽힌횟수": v0["reads"] if v0 else 0, "판독카메라": v0["cams"] if v0 else None,
                          "판독시차_s": v0["read_minus_cross_s"] if v0 else None, "해독_ms": v0["decode_ms"] if v0 else None,
                          "다른코드": [x["code"] for x in vs[1:]] or None,
                          "조도_lux": lux_at(e["crossed_ts"]), "조명": light_at(e["crossed_ts"]),
                          "노출_us": (v0 or near or {}).get("exposure_us" if v0 else "exposure"),
                          "게인": (v0 or near or {}).get("gain"),
                          "노출출처": "이 차 판독" if v0 else ("가까운 판독(5분 안)" if near else None)})
        vin = {"판독기록": len([v for v in V if R0 <= v["ts_epoch"] < R1])}
        for dirn in ("load", "unload", "all"):
            cg = [c for c in cargo if dirn == "all" or c["방향"] == KO[dirn]]; hit = [c for c in cg if c["VIN해독"]]
            bx = [c for c in cg if c["bbox"]["검출"] is not None]
            vin[KO.get(dirn, "전체")] = {"화물": len(cg), "VIN해독": len(hit), "인식률_pct": round(100 * len(hit) / len(cg), 1) if cg else None,
                                       "bbox검출": sum(c["bbox"]["검출"] is True for c in bx), "bbox판정가능": len(bx),
                                       "bbox검출률_pct": round(100 * sum(c["bbox"]["검출"] is True for c in bx) / len(bx), 1) if bx else None,
                                       "제조사": dict(Counter(c["제조사"] for c in hit)), "방법": dict(Counter(c["레인"][0] if c["레인"] else "-" for c in hit))}
        dets = [v for v in V if R0 <= v["ts_epoch"] < R1]
        for grp, cs in (("근거리_cam1·2", ("cam1", "cam2")), ("원거리_cam3·4", ("cam3", "cam4"))):
            xs = [v for v in dets if v["cam"] in cs]
            for k, kk in (("exposure", "노출_us"), ("gain", "게인"), ("decode_ms", "해독_ms")):
                ys = [x[k] for x in xs if x[k] is not None]
                if ys: vin.setdefault(grp, {})[kk] = {"min": r1(min(ys)), "중앙": r1(st.median(ys)), "max": r1(max(ys))}
        lx = [lux[m] for m, t in LUX_T.items() if R0 <= t < R1]
        lights = Counter(light_at(t) for t in range(int(R0), int(R1), 60))
        sessions.append({"session": sid, "date": day, "folder": name, "nvr": [hms(n0), hms(n1)], "real": [hms(R0), hms(R1)],
                         "minutes": round((n1 - n0) / 60, 1), "nvr_offset_s": off,
                         "조도_lux": {"min": min(lx), "중앙": r1(st.median(lx)), "max": max(lx)} if lx else None,
                         "조명_분": dict(lights), "video": video, "count": count, "vin": vin, "화물": cargo})

days = defaultdict(Counter)
for s in sessions:
    c, v = s["count"], s["vin"]["전체"]
    days[s["date"]].update({k: c[k] for k in ("선적_화물", "하역_화물", "선적_제외", "하역_제외", "총")} |
                           {"VIN해독": v["VIN해독"], "bbox검출": v["bbox검출"], "bbox판정가능": v["bbox판정가능"]})
out = {"생성": datetime.now().strftime("%Y-%m-%d %H:%M"),
       "규칙": {"세션": f"날짜 폴더의 cam5 조각이 {a.gap:.0f} s 넘게 안 끊긴 구간 (실제 시각 = NVR − 오프셋)",
              "NVR오프셋": {d: v for d, v in sorted(offset.items())},
              "COUNT": "현장 count.db (사람이 고친 판정·무효 반영). 화물 = 유효화물, 제외 = 세이프티카·작업차 등. 판정지연 = 통과 → 판정 초",
              "VIN해독": "현장 detections.db 실시간 판독을 대시보드 CountSync 규칙(통과 10 s, 카메라 방향, 시차 보정 ±1 s, 120 s 정지 제외)으로 붙임",
              "해독방법": LANE_KO | {"레인": "읽힌 통과의 첫 판독 레인 기준"},
              "bbox": f"NVR VIN 영상(cam1~4)에 현장 모델(vin261209_dark, imgsz 640)을 초당 5장 돌린 오프라인 검출. 판독 시각 ±{BOX_WIN} s, 방향 카메라, conf ≥ 0.25 = 검출. null = 영상 없음",
              "제조사": "읽힌 라벨 형식 추정(CODE39 기아 / I25 숫자 현대·제네시스 / 17자 VIN WMI). 안 읽히면 미상",
              "조도": "VIN PC 조도 센서 1분 평균(조명 밖 주변광)", "조명": "Matter 플러그 스위치 기록(journal, 11/24~) 기준 마지막 상태",
              "노출·게인": "판독 시 카메라 값. 안 읽힌 차는 같은 방향 카메라의 5분 안 가까운 판독 값"},
       "날짜별": {d: dict(c) | {"VIN인식률_pct": round(100 * c["VIN해독"] / (c["선적_화물"] + c["하역_화물"]), 1) if c["선적_화물"] + c["하역_화물"] else None}
               for d, c in sorted(days.items())},
       "세션": sessions}
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
print(a.out, len(sessions), "sessions", "offsets", {d: v["s"] for d, v in offset.items()})
for s in sessions:
    c, v = s["count"], s["vin"]["전체"]
    print(s["session"], s["real"], ",".join(s["video"]), "| cov", c["가동률_pct"], "선화", c["선적_화물"], "하화", c["하역_화물"],
          "선제", c["선적_제외"], "하제", c["하역_제외"], "총", c["총"], "| VIN", v["VIN해독"], "/", v["화물"], v["제조사"], "bbox", v["bbox검출"], "/", v["bbox판정가능"])

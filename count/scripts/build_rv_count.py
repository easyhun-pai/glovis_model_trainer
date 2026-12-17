"""보고서용 COUNT 검수 페이지 데이터 (6개 시험 구간, 현장 이벤트 전부).

입력: data/REVIEW/sel.json (구간별 현장 이벤트), data/REVIEW/small/ (현장 클립·스크린샷을 카운트 PC 에서 줄인 것)
출력: data/REVIEW/count_page/{items.json, a/###.jpg}
  아틀라스: 기준선 통과 스크린샷(박스·선 그려짐) 480x270, 8x6.
그룹: suspect(의심 화물) / cargo(화물 판정) / exclude(제외 판정). 사전 라벨: 화물 판정 → cargo, 제외 → safety.
의심: 표식이 일부 잡힘, 같은 방향 2초 안 연속 통과, 그 구간 작업과 반대 방향.
"""
import json, subprocess
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "data/REVIEW"; SM = R / "small"; OUT = R / "count_page"
(OUT / "a").mkdir(parents=True, exist_ok=True)
TW, TH, COLS, ROWS = 480, 270, 8, 6
S = json.load(open(R / "sel.json", encoding="utf8"))
WIN = {"w1": ("12/8 현대 하역", "unload", "VIKING DRIVE 현대 하역 1,000대", "13:37~16:28"),
       "w2": ("12/9 테슬라 하역·선적", None, "GLOVIS LEGEND 테슬라 하역 360 · 선적 188 (기타 149·현대 39)", "17:08~18:53"),
       "w3": ("12/11 GM 하역·현대 선적", None, "HYPERION RAY GM 하역 1,399 (09:59 전 물량 포함) · 선적 396", "09:59~14:19"),
       "w4": ("12/12 수입차 하역", "unload", "GRAND PIONEER 수입차 하역 995대", "12:25~16:22"),
       "w5": ("12/14 현대 선적", "load", "GLOVIS COMPANION 현대 선적 201대", "16:55~17:52"),
       "w6": ("12/15 기아 하역", "unload", "GLOVIS CARAVEL 기아 하역 499대", "17:10~18:01")}
ev = sorted(S["events"], key=lambda e: (e["w"], e["crossed_ts"]))
last = {}
items = []
for e in ev:
    k = (e["w"], e["direction"]); gap = e["crossed_ts"] - last.get(k, -1e9); last[k] = e["crossed_ts"]
    flags = []
    cargo = e["vehicle_class"] == "cargo"
    if cargo and (e["marks_plate"] or e["marks_beacon"] or e["marks_number"]): flags.append("표식 일부")
    if gap < 2.0: flags.append(f"같은 방향 {gap:.1f}초 뒤")
    main = WIN[e["w"]][1]
    if main and e["direction"] != main: flags.append("작업과 반대 방향")
    g = "exclude" if not cargo else ("suspect" if flags else "cargo")
    items.append({"id": e["id"], "v": e["w"], "g": g, "p": "cargo" if cargo else "safety", "t": e["crossed_at"][11:21],
                  "d": e["direction"], "why": (e["reason"] or "") + ("  · " + " · ".join(flags) if flags else ""),
                  "clip": SM / Path(e["clip_path"]).name, "shot": SM / Path(e["screenshot_path"]).name})


def fit(im):
    t = np.full((TH, TW, 3), 16, np.uint8)
    if im is None: return t
    s = min(TW / im.shape[1], TH / im.shape[0]); q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    y, x = (TH - q.shape[0]) // 2, (TW - q.shape[1]) // 2; t[y:y + q.shape[0], x:x + q.shape[1]] = q; return t


# 아틀라스
N = COLS * ROWS
for a0 in range(0, len(items), N):
    sheet = np.zeros((TH * ROWS, TW * COLS, 3), np.uint8)
    for i, it in enumerate(items[a0:a0 + N]):
        it["a"], it["i"] = a0 // N, i
        im = cv2.imread(str(it["shot"])) if it["shot"].exists() else None
        sheet[(i // COLS) * TH:(i // COLS + 1) * TH, (i % COLS) * TW:(i % COLS + 1) * TW] = fit(im)
    cv2.imwrite(str(OUT / "a" / f"{a0 // N:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])
print("atlas", (len(items) + N - 1) // N)

for it in items: it.pop("clip"); it.pop("shot")
win = {w: {"name": a, "gt": c, "span": s} for w, (a, _, c, s) in WIN.items()}
json.dump({"items": items, "grid": [COLS, ROWS], "win": win}, open(OUT / "items.json", "w", encoding="utf8"), ensure_ascii=False)
from collections import Counter
print(Counter((i["v"], i["g"]) for i in items))

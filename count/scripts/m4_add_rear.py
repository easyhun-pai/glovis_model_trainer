"""rc-m4 라벨링 페이지에 '뒤쪽 번호판' 그룹(g6)을 추가한다 (12/9 사용자 요청).
대상: 선적 방향(카메라가 차 뒤를 봄) 제외 차량 중 번호판이 한 장도 안 잡힌 차 — rc-m3 가 뒤쪽 번호판을 거의 못 잡음.
 - 12/7·12/8: 556대 중 무작위 --n 대 (이미 페이지에 있는 카드는 키·chunk 를 그대로 두고 그룹만 g6 로 옮김 → 저장된 검수 유지)
 - 12/9 우리 차 테슬라 시험 선적 5회 (새 카드, chunk c900)
번호판 후보는 YOLOE 텍스트 프롬프트("license plate", conf >= --pconf)로 미리 그린다. 다른 표식은 rc-m3 예측(conf >= 0.4).
"""
import argparse, json, random
from pathlib import Path
import cv2, numpy as np, pandas as pd
from ultralytics import YOLO, YOLOE
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "runs/count/review/marks_m4"
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); ap.add_argument("--pconf", type=float, default=0.2); a = ap.parse_args()
M = json.load(open(OUT / "items.json", encoding="utf-8")); items = M["items"]; byk = {x["k"]: x for x in items}
if any(g["id"] == "g6" for g in M["groups"]): raise SystemExit("g6 already added")
D7 = ROOT / "data/COUNT/site_1207-08"; D9 = ROOT / "data/COUNT/site_1209"
ev = json.load(open(D7 / "events_db.json", encoding="utf-8"))["rows"]
cand = [e for e in ev if e["direction"] == "load" and e["vehicle_class"] == "exclude" and e["marks_plate"] == 0]
random.seed(12); pick = sorted(random.sample(cand, min(a.n, len(cand))), key=lambda e: e["id"])
today = [e for e in json.load(open(D9 / "events_db.json", encoding="utf-8"))["rows"] if e["direction"] == "load"]
tp = YOLOE(str(ROOT / "_model_/count/yoloe-11l-seg.pt")); tp.set_classes(["license plate"], tp.get_text_pe(["license plate"]))
mk = YOLO(str(ROOT / "count/models/marks_r3.pt"))
def src(e, base):
    day = e["crop_path"].split("/")[1]; return day, base / "crops" / day / Path(e["crop_path"]).name
def plates(im, s):
    r = tp.predict(im, conf=a.pconf, verbose=False)[0]
    return [[0, round(x1 * s), round(y1 * s), round(x2 * s), round(y2 * s)] for (x1, y1, x2, y2) in r.boxes.xyxy.tolist()]
moved, new = 0, []
for e in pick:
    day, p = src(e, D7); k = f"{day}/{e['id']:06d}"; x = byk[k]
    im = cv2.imread(str(p)); s = x["s"]
    x["b"] = [b for b in x["b"] if b[0] != 0] + plates(im, s); x["g"] = "g6"; moved += 1
sheet_rows, y = [], 0
for e in today:
    day, p = src(e, D9); im = cv2.imread(str(p)); H, W = im.shape[:2]; s = min(1, 720 / W)
    b = [[int(c), round(x1 * s), round(y1 * s), round(x2 * s), round(y2 * s)] for r in mk.predict(im, imgsz=640, conf=0.4, verbose=False)
         for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()) if int(c) != 0] + plates(im, s)
    sm = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
    sheet_rows.append(sm)
    new.append(dict(k=f"{day}/{e['id']:06d}", g="g6", c="c900", w=sm.shape[1], h=sm.shape[0], s=round(s, 5), sy=y, sW=720, sh="sh/900.jpg",
                    n=f"#{e['id']} 12/09 {e['crossed_at'][11:19]} (우리 차 시험)", dir="load",
                    rs=("화물 · " if e["vehicle_class"] == "cargo" else "제외 · ") + (e["reason"] or ""), b=b)); y += sm.shape[0]
sheet = np.zeros((y, 720, 3), np.uint8); y = 0
for sm in sheet_rows: sheet[y:y + sm.shape[0], :sm.shape[1]] = sm; y += sm.shape[0]
for x in new: x["sH"] = y
cv2.imwrite(str(OUT / "sh/900.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
items += new
g6 = dict(id="g6", name="⑥ 뒤쪽 번호판", short="선적 방향(차 뒤) 번호판 그리기",
          desc=f"선적 방향은 카메라가 차 뒤를 봅니다. 제외 차량인데 번호판이 한 장도 안 잡힌 차 {len(pick)}대(12/7·12/8 무작위) + 12/9 우리 차 시험 {len(new)}회. "
               "빨간 번호판 후보는 YOLOE 자동 초안이라 틀린 건 지우고, 빠진 뒤쪽 번호판은 그려 주세요.")
M["groups"].insert(1, g6)
json.dump(M, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("moved", moved, "new", len(new), "plate prefill", sum(1 for x in items if x["g"] == "g6" and any(b[0] == 0 for b in x["b"])))

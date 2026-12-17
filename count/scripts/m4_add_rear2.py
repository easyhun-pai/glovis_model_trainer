"""⑥ 뒤쪽 번호판: m4_rear_dump.py 로 뽑은 선적 방향 크롭(data/COUNT/rear_m4)에서 뒤쪽 번호판 후보를 골라 라벨링 페이지에 추가한다.
YOLOE 텍스트("license plate", conf >= --pconf)가 번호판을 찾았는데 rc-m3(conf >= 0.4)는 못 찾은 크롭 = 학습할 가치가 큰 크롭.
차량당 최대 --per 장(번호판이 큰 순), 최대 --max 장. 새 카드는 chunk c901~, 시트 sh/901~.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO, YOLOE
ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "data/COUNT/rear_m4"; OUT = ROOT / "runs/count/review/marks_m4"
ap = argparse.ArgumentParser(); ap.add_argument("--pconf", type=float, default=0.25); ap.add_argument("--per", type=int, default=2); ap.add_argument("--max", type=int, default=200); a = ap.parse_args()
tp = YOLOE(str(ROOT / "_model_/count/yoloe-11l-seg.pt")); tp.set_classes(["license plate"], tp.get_text_pe(["license plate"]))
mk = YOLO(str(ROOT / "count/models/marks_r3.pt"))
M = json.load(open(OUT / "items.json", encoding="utf-8")); have = {x["k"] for x in M["items"]}
cands = []
for jl in sorted(SRC.glob("*.jsonl")):
    for r in map(json.loads, open(jl, encoding="utf-8")):
        best = []
        for f in r["files"]:
            im = cv2.imread(str(SRC / f))
            pl = tp.predict(im, conf=a.pconf, verbose=False)[0].boxes
            if not len(pl): continue
            m = mk.predict(im, imgsz=640, conf=0.25, verbose=False)[0].boxes
            if any(int(c) == 0 and cf >= 0.4 for c, cf in zip(m.cls.tolist(), m.conf.tolist())): continue
            area = max((b[2] - b[0]) * (b[3] - b[1]) for b in pl.xyxy.tolist())
            best.append((area, f, im, pl.xyxy.tolist(), [(int(c), b) for c, cf, b in zip(m.cls.tolist(), m.conf.tolist(), m.xyxy.tolist()) if cf >= 0.4]))
        best.sort(key=lambda z: -z[0]); cands += [(r, z) for z in best[:a.per]]
cands = cands[:a.max]; print("candidates", len(cands), flush=True)
new = []; sheet_rows = []
for n, (r, (area, f, im, pl, other)) in enumerate(cands):
    H, W = im.shape[:2]; s = min(1, 720 / W); sm = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
    b = [[c, *[round(v * s) for v in bb]] for c, bb in other] + [[0, *[round(v * s) for v in bb]] for bb in pl]
    k = f"rear/{Path(f).stem}"
    if k in have: continue
    new.append(dict(k=k, g="g6", c=f"c{901 + n // 40}", w=sm.shape[1], h=sm.shape[0], s=round(s, 5), n=f"12/07 {r['t']} 선적 · {f.split('_')[-1][0]}번째 크롭",
                    dir="load", rs=f"{'화물' if r['decision'] == 'cargo' else '제외'} · {r['reason']} (영상 재생 판정)", b=b, _im=sm))
for s0 in range(0, len(new), 12):
    grp = new[s0:s0 + 12]; Hs = sum(x["_im"].shape[0] for x in grp); sheet = np.zeros((Hs, 720, 3), np.uint8); y = 0; name = f"sh/{901 + s0 // 12:03d}.jpg"
    for x in grp:
        im = x.pop("_im"); sheet[y:y + im.shape[0], :im.shape[1]] = im; x.update(sh=name, sy=y, sH=Hs, sW=720); y += im.shape[0]
    cv2.imwrite(str(OUT / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
M["items"] += new
g = [g for g in M["groups"] if g["id"] == "g6"][0]
g["name"] = "⑥ 뒤쪽 번호판"; g["short"] = "선적 방향, 차 뒤 번호판 그리기"
g["desc"] = (f"선적 방향은 카메라가 차 뒤를 봅니다. 12/7 램프 영상을 다시 돌려 멀리서 다가올 때 크롭 {len(new)}장(YOLOE 는 번호판을 찾았는데 rc-m3 는 못 찾은 것) + 12/9 우리 차 시험 5회. "
             "빨간 번호판 박스는 YOLOE 자동 초안이라 틀린 건 지우고 빠진 건 그려 주세요. 창문의 QR 스티커는 창문 번호가 아닙니다.")
json.dump(M, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("added", len(new), "sheets", (len(new) + 11) // 12)

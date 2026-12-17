"""⑦ 작업차 → 화물: 12/9 선적 화물로 센 작업차(#5551 #5553 #5554, 사용자 확인)를 라벨링 페이지에 추가한다.
#5557 추가. 크롭은 NVR cam5 영상을 m4_rear_dump.py 로 다시 돌려 뽑은 판정 크롭 8장씩(data/COUNT/work_m4). 3대 다 사유 '0/8 크기' = 표식을 하나도 못 찾음.
미리 그린 박스: rc-m3(conf >= 0.4) + YOLOE 번호판(conf >= --pconf). 새 카드는 chunk c910, 시트 sh/910~.
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO, YOLOE
ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "data/COUNT/work_m4"; OUT = ROOT / "runs/count/review/marks_m4"
EV = {"a_1804": (5551, "13:32:22"), "b_1657": (5553, "15:55:37"), "b_2144": (5554, "15:55:54"), "c_": (5557, "16:28:37"), "d_1543": (5558, "16:33:23"), "d_5124": (5560, "16:35:22"), "e_1637": (5563, "16:44:27"), "f_1791": (5565, "17:08:42"),
      # 12/12 (사용자: 이날 선적·하역으로 센 건 전부 작업차)
      "1212a_1697": (7821, "11:10:21", "12/12", "unload"), "1212a_2621": (7822, "11:10:52", "12/12", "load"), "1212b_1671": (7823, "11:17:15", "12/12", "unload"),
      "1212c_1678": (7824, "11:30:13", "12/12", "load"), "1212d_1726": (7827, "11:43:43", "12/12", "unload"), "1212d_1763": (7828, "11:43:44", "12/12", "load"),
      "1212e_1413": (7832, "12:25:40", "12/12", "unload"), "1212e_2550": (7833, "12:26:18", "12/12", "load")}  # 영상_프레임 앞부분 → (이벤트, 시각[, 날짜, 방향])
ap = argparse.ArgumentParser(); ap.add_argument("--pconf", type=float, default=0.25); a = ap.parse_args()
M = json.load(open(OUT / "items.json", encoding="utf-8"))
have = {x["k"] for x in M["items"]}
sh0 = 910 + len({x["sh"] for x in M["items"] if x["g"] == "g7"})
tp = YOLOE(str(ROOT / "_model_/count/yoloe-11l-seg.pt")); tp.set_classes(["license plate"], tp.get_text_pe(["license plate"]))
mk = YOLO(str(ROOT / "count/models/marks_r3.pt"))
new = []
for f in sorted(SRC.glob("*.jpg")):
    if not any(f.stem.startswith(k) for k in EV): continue
    key = next(k for k in EV if f.stem.startswith(k)); eid, t, day, op = (*EV[key], "12/09", "load")[:4]
    if f"work/{eid}_{f.stem.split('_')[-1]}" in have: continue
    im = cv2.imread(str(f)); H, W = im.shape[:2]; s = min(1, 720 / W)
    r = mk.predict(im, imgsz=640, conf=0.4, verbose=False)[0].boxes
    b = [[int(c), *[round(v * s) for v in bb]] for c, bb in zip(r.cls.tolist(), r.xyxy.tolist())]
    if not any(x[0] == 0 for x in b): b += [[0, *[round(v * s) for v in bb]] for bb in tp.predict(im, conf=a.pconf, verbose=False)[0].boxes.xyxy.tolist()]
    sm = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
    new.append(dict(k=f"work/{eid}_{f.stem.split('_')[-1]}", g="g7", c="c910", w=sm.shape[1], h=sm.shape[0], s=round(s, 5),
                    n=f"#{eid} {day} {t} 작업차 · {int(f.stem.split('_')[-1]) + 1}번째 크롭", dir=op, rs="화물로 셈 · 0/8 크기 (실제 작업차)", b=b, _im=sm))
for s0 in range(0, len(new), 12):
    grp = new[s0:s0 + 12]; Hs = sum(x["_im"].shape[0] for x in grp); sheet = np.zeros((Hs, 720, 3), np.uint8); y = 0; name = f"sh/{sh0 + s0 // 12:03d}.jpg"
    for x in grp:
        im = x.pop("_im"); sheet[y:y + im.shape[0], :im.shape[1]] = im; x.update(sh=name, sy=y, sH=Hs, sW=720); y += im.shape[0]
    cv2.imwrite(str(OUT / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
M["items"] += new
if not any(g["id"] == "g7" for g in M["groups"]): M["groups"].insert(2, dict(id="g7", name="⑦ 작업차 (화물로 셈)", short="작업차 번호판·표식 그리기",
    desc="12/9 선적 화물로 잘못 센 작업차(#5551 승합차, #5553 SUV, #5554 트럭, #5557). 표식을 하나도 못 찾아 크기로 화물 판정됨. "
         "NVR 영상에서 다가올 때부터 지나갈 때까지 8장씩. 앞·뒤 번호판 등 보이는 표식을 전부 그려 주세요. 빨간 번호판 박스는 YOLOE 초안."))
json.dump(M, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("added", len(new), "with boxes", sum(1 for x in new if x["b"]), "plates", sum(1 for x in new if any(z[0] == 0 for z in x["b"])))

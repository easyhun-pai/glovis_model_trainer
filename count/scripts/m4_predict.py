"""rc-m4 데이터 1단계: 현장 판정 크롭(COUNT media *_crop.jpg)에 현재 표식 모델(rc-m3)을 돌려 박스를 저장한다.
입력: data/COUNT/site_1207-08/{events_db.json, crops/<날짜>/*_crop.jpg}
출력: data/COUNT/site_1207-08/pred_m3.csv (file,id,cls,conf,x1,y1,x2,y2,W,H)
"""
import json, sys
from pathlib import Path
import cv2, pandas as pd
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/COUNT/site_1207-08"
model = YOLO(str(ROOT / "count/models/marks_r3.pt"))
ev = json.load(open(D / "events_db.json", encoding="utf-8"))["rows"]
rows, B = [], 16
items = [(e["id"], D / "crops" / e["crop_path"].split("/")[1] / Path(e["crop_path"]).name) for e in ev if e.get("crop_path")]
items = [(i, p) for i, p in items if p.exists()]
for s in range(0, len(items), B):
    chunk = items[s:s + B]; ims = [cv2.imread(str(p)) for _, p in chunk]
    for (i, p), im, r in zip(chunk, ims, model.predict(ims, imgsz=640, conf=0.15, device=0, half=True, verbose=False)):
        H, W = im.shape[:2]
        if not len(r.boxes): rows.append(dict(file=f"{p.parent.name}/{p.name}", id=i, cls=-1, conf=0, x1=0, y1=0, x2=0, y2=0, W=W, H=H))
        for (x1, y1, x2, y2), cf, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
            rows.append(dict(file=f"{p.parent.name}/{p.name}", id=i, cls=k, conf=round(cf, 3), x1=round(x1), y1=round(y1), x2=round(x2), y2=round(y2), W=W, H=H))
    if s % 800 == 0: print(s, len(items), flush=True)
pd.DataFrame(rows).to_csv(D / "pred_m3.csv", index=False); print("rows", len(rows))

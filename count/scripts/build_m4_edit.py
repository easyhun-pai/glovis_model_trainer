"""rc-m4 표식 라벨링 페이지 데이터 (count/web/marks_m4.html).
현장 판정 크롭(12/7·12/8)에 rc-m3 예측 박스(conf >= --pre)를 미리 그려 그룹별로 내보낸다.
그룹: g1 수동 수정(제외→화물) / g2 화물인데 표식 / g3 제외·판정 약함 / g4 화물·표식 없음 샘플 / g5 제외·판정 강함
db: m4/<chunk> 의 m 맵 {키: {b:[[cls,x1,y1,x2,y2]..](페이지 좌표), d:1, x:1(학습 제외)}}. 반영 시 s(축척)로 원본 좌표로 되돌린다.
출력: runs/count/review/marks_m4/{index.html, items.json, img/NNNN.jpg}
"""
import argparse, json, random, re, shutil
from pathlib import Path
import cv2, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "data/COUNT/site_1207-08"; OUT = ROOT / "runs/count/review/marks_m4"
ap = argparse.ArgumentParser(); ap.add_argument("--pre", type=float, default=0.4); ap.add_argument("--maxw", type=int, default=720)
ap.add_argument("--neg", type=int, default=160); ap.add_argument("--chunk", type=int, default=40); a = ap.parse_args()
ev = {e["id"]: e for e in json.load(open(D / "events_db.json", encoding="utf-8"))["rows"]}
pr = pd.read_csv(D / "pred_m3.csv"); pr = pr[pr.cls >= 0]
FP = {5388: "일반 차량인데 선적 화물로 들어감 (12/8 사용자 메모)"}
GROUPS = [
    dict(id="g1", name="① 쏘나타 수동 수정 48", short="제외→화물로 고친 차. 잘못 잡힌 표식 지우기",
         desc="12/8 흰색 신형 쏘나타 화물인데 표식 때문에 제외됐던 차. 뒷유리 서류·스티커 등 틀린 박스를 지워 주세요. 진짜 표식이 있으면 남깁니다."),
    dict(id="g2", name="② 화물인데 표식 잡힘", short="오탐이면 지우고, 세이프티카면 빠진 표식 그리기",
         desc="화물로 판정됐지만 표식이 1장 이상 잡힌 차. 화물이면 틀린 박스를 지우고, 실제 세이프티·작업차(rc7 부작용 후보)면 빠진 표식을 그려 주세요."),
    dict(id="g3", name="③ 제외 · 판정 약함", short="표식 2~3장으로 겨우 제외된 차",
         desc="제외 판정이지만 근거가 약한 차(가장 많이 잡힌 종류가 3장 이하). 빠진 표식 추가, 틀린 박스 삭제."),
    dict(id="g4", name="④ 화물 · 표식 없음 샘플", short="놓친 번호판·경광등 없는지 확인",
         desc=f"표식이 하나도 안 잡힌 화물 무작위 {a.neg}장. 대부분 그대로 맞음, 놓친 표식만 그려 주세요."),
    dict(id="g5", name="⑤ 제외 · 판정 강함", short="여유 있으면. 빠진 박스 보강",
         desc="표식이 4장 이상 잡혀 확실히 제외된 차. 시간이 남으면 빠진 박스만 보강해 주세요."),
]
def group(e):
    man = "수동" in (e["reason"] or ""); k = (e["marks_plate"], e["marks_beacon"], e["marks_number"])
    if man: return "g1"
    if e["vehicle_class"] == "cargo": return "g2" if any(k) or e["id"] in FP else "g4"
    return "g3" if max(k) <= 3 else "g5"
by = {g["id"]: [] for g in GROUPS}
for e in ev.values():
    if e.get("crop_path"): by[group(e)].append(e)
random.seed(9); by["g4"] = sorted(random.sample(by["g4"], min(a.neg, len(by["g4"]))), key=lambda e: e["id"])
by["g3"].sort(key=lambda e: (max(e["marks_plate"], e["marks_beacon"], e["marks_number"]), e["id"]))
if OUT.exists(): shutil.rmtree(OUT)
(OUT / "img").mkdir(parents=True)
P = {i: g for i, g in pr.groupby("id")}
items = []
for g in GROUPS:
    for e in sorted(by[g["id"]], key=lambda e: e["id"]) if g["id"] != "g3" else by[g["id"]]:
        day = e["crop_path"].split("/")[1]; src = D / "crops" / day / Path(e["crop_path"]).name
        im = cv2.imread(str(src)); H, W = im.shape[:2]; s = min(1, a.maxw / W)
        if s < 1: im = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        n = len(items); cv2.imwrite(str(OUT / "img" / f"{n:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 84])
        p = P.get(e["id"]); b = [] if p is None else [[int(r.cls), round(r.x1 * s), round(r.y1 * s), round(r.x2 * s), round(r.y2 * s)] for r in p.itertuples() if r.conf >= a.pre]
        rs = re.sub(r"\s+", " ", (e["reason"] or "").replace("크롭", "크롭")); rs = ("화물 · " if e["vehicle_class"] == "cargo" else "제외 · ") + rs
        if e["id"] in FP: rs += " · " + FP[e["id"]]
        items.append(dict(k=f"{day}/{e['id']:06d}", g=g["id"], c=f"c{n // a.chunk:03d}", img=f"img/{n:04d}.jpg", w=im.shape[1], h=im.shape[0], s=round(s, 5),
                          n=f"#{e['id']} {day[4:6]}/{day[6:]} {e['crossed_at'][11:19]}", dir=e["direction"], rs=rs, b=b))
# 파일 수를 줄이려고 12장씩 세로로 이어 붙인 시트(sh/NNN.jpg)로 묶는다. 페이지는 배경 위치로 잘라 보여 준다.
(OUT / "sh").mkdir()
for s0 in range(0, len(items), 12):
    grp = items[s0:s0 + 12]; ims = [cv2.imread(str(OUT / x["img"])) for x in grp]; Hs = sum(i.shape[0] for i in ims)
    sheet = __import__("numpy").zeros((Hs, a.maxw, 3), "uint8"); y = 0; name = f"sh/{s0 // 12:03d}.jpg"
    for x, im in zip(grp, ims):
        sheet[y:y + im.shape[0], :im.shape[1]] = im; x.update(sh=name, sy=y, sH=Hs, sW=a.maxw); x.pop("img"); y += im.shape[0]
    cv2.imwrite(str(OUT / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
json.dump(dict(groups=GROUPS, items=items), open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
shutil.copy(ROOT / "count/web/marks_m4.html", OUT / "index.html")
print({g["id"]: len(by[g["id"]]) for g in GROUPS}, "items", len(items))

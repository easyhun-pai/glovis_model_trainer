"""rc-m4 표식 데이터셋: rc-m3 데이터셋(data/COUNT/marks/ds) + rc-m4 라벨링 페이지 검수 결과.
검수 결과 = 아티팩트 db m4/<chunk> 의 m 맵을 받아 둔 JSON (data/COUNT/m4_db_YYYYMMDD.json, {chunk: {키: {b, d, x}}}).
  d=1 인 것만, x=1(학습 제외)은 뺀다. b 는 페이지 좌표 → items.json 의 s(축척)로 나눠 원본 크롭 좌표.
원본 크롭: 20261207·08 → site_1207-08/crops, 20261209 → site_1209/crops, rear/ → rear_m4, work/ → work_m4, div/ → div_m4/<날>.
나누기: 차량 단위로 10% 를 val (같은 차의 다른 크롭이 train·val 에 갈리지 않게).
출력: data/COUNT/marks/ds_m4/{images,labels}/{train,val} + data.yaml  (rc-m3 데이터는 하드링크)
"""
import argparse, json, os, random, re, shutil, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[2]; C = ROOT / "data/COUNT"; MK = C / "marks"
sys.path.insert(0, str(Path(__file__).parent))
ap = argparse.ArgumentParser(); ap.add_argument("--db", default=str(C / "m4_db_20261212.json")); ap.add_argument("--val", type=float, default=0.1)
ap.add_argument("--out", default=str(MK / "ds_m4")); ap.add_argument("--seed", type=int, default=4); a = ap.parse_args()
out = Path(a.out)
if out.exists(): shutil.rmtree(out)
# 1) rc-m3 데이터 그대로 (하드링크)
for sp in ("train", "val"):
    for kind in ("images", "labels"):
        (out / kind / sp).mkdir(parents=True)
        for f in (MK / "ds" / kind / sp).iterdir(): os.link(f, out / kind / sp / f.name)
n3 = {sp: len(os.listdir(out / "images" / sp)) for sp in ("train", "val")}
# 2) rc-m4 검수 결과
M = json.load(open(ROOT / "runs/count/review/marks_m4/items.json", encoding="utf-8")); IT = {x["k"]: x for x in M["items"]}
db = {k: v for ch in json.load(open(a.db, encoding="utf-8")).values() for k, v in ch.items()}
crop = {}
for site in ("site_1207-08", "site_1209"):
    for e in json.load(open(C / site / "events_db.json", encoding="utf-8"))["rows"]:
        if e.get("crop_path"): crop[f"{e['crop_path'].split('/')[1]}/{e['id']:06d}"] = C / site / "crops" / e["crop_path"].split("/")[1] / Path(e["crop_path"]).name
WORK = {5551: "a_1804", 5553: "b_1657", 5554: "b_2144", 5557: "c_", 5558: "d_1543", 5560: "d_5124", 5563: "e_1637", 5565: "f_1791",
        7821: "1212a_1697", 7822: "1212a_2621", 7823: "1212b_1671", 7824: "1212c_1678", 7827: "1212d_1726", 7828: "1212d_1763", 7832: "1212e_1413", 7833: "1212e_2550"}
def source(k):
    if k[:2] == "20": return crop.get(k), k
    kind, stem = k.split("/", 1)
    if kind == "rear": return C / "rear_m4" / f"{stem}.jpg", f"rear/{stem.rsplit('_', 1)[0]}"
    if kind == "div": return C / "div_m4" / stem.split("_")[0] / f"{stem}.jpg", f"div/{stem.rsplit('_', 1)[0]}"
    if kind == "work":
        eid, i = map(int, stem.split("_")); pre = WORK[eid]
        f = [p for p in (C / "work_m4").glob(f"{pre}*_{i}.jpg")]; return (f[0] if len(f) == 1 else None), f"work/{eid}"
    return None, k
rows, skip = [], {"미검수": 0, "학습 제외": 0, "원본 없음": 0}
for k, x in IT.items():
    r = db.get(k)
    if not r or not r.get("d"): skip["미검수"] += 1; continue
    if r.get("x"): skip["학습 제외"] += 1; continue
    p, veh = source(k)
    if not p or not Path(p).exists(): skip["원본 없음"] += 1; continue
    rows.append((k, Path(p), veh, r.get("b") or [], x["s"]))
vehs = sorted({v for *_, v, _, _ in [(r[0], r[1], r[2], r[3], r[4]) for r in rows]}); random.Random(a.seed).shuffle(vehs)
val = set(vehs[:round(len(vehs) * a.val)])
nb = {"train": 0, "val": 0}; ni = {"train": 0, "val": 0}; cls_n = [0, 0, 0]
for k, p, veh, boxes, s in rows:
    sp = "val" if veh in val else "train"; im = cv2.imread(str(p)); H, W = im.shape[:2]
    name = "m4__" + re.sub(r"[^0-9A-Za-z_]", "_", k) + ".jpg"; os.link(p, out / "images" / sp / name)
    lines, seen = [], set()
    for c, x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = (max(0, min(W, x1 / s)), max(0, min(H, y1 / s)), max(0, min(W, x2 / s)), max(0, min(H, y2 / s)))
        if x2 - x1 < 2 or y2 - y1 < 2 or (c, round(x1), round(y1), round(x2), round(y2)) in seen: continue  # 너무 작은 것·완전 중복 제거
        seen.add((c, round(x1), round(y1), round(x2), round(y2))); cls_n[int(c)] += 1
        lines.append(f"{int(c)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    (out / "labels" / sp / name.replace(".jpg", ".txt")).write_text("\n".join(lines)); ni[sp] += 1; nb[sp] += len(lines)
(out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n  1: beacon\n  2: number\n", encoding="utf-8")
print("rc-m3", n3, "| rc-m4 images", ni, "boxes", nb, "plate/beacon/number", cls_n, "| skip", skip, "| vehicles", len(vehs), "val", len(val))

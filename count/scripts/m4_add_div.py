"""⑧ 12/9 야간 · ⑨ 12/12 하역: 램프 영상(NVR cam5)을 m4_rear_dump.py --op any 로 다시 돌려 뽑은 판정 크롭(data/COUNT/div_m4/<날>)에서
날마다 --n 장을 골라 라벨링 페이지에 추가한다. 배경·조명·거리 다양성 + 애매한 크롭 위주.
  - 차량당 1장(모자라면 2장). 너무 작은 크롭(폭 < --minw)은 뺀다.
  - rc-m3 conf 0.15~0.5 박스가 있는 크롭 = 애매 → 먼저 뽑고, 나머지는 (화물/제외 × 방향 × 구간) 칸을 돌아가며 거리(크롭 순번)를 섞어 채운다.
미리 그린 박스: rc-m3 conf >= --pre. 새 카드 chunk c920~ (50장씩), 시트 sh/930~.
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "data/COUNT/div_m4"; OUT = ROOT / "runs/count/review/marks_m4"
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--pre", type=float, default=0.3)
ap.add_argument("--minw", type=int, default=160); ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
DAYS = [("1209e", "g8", "12/09", "⑧ 12/9 야간", "해질녘~야간 조명(17:30·18:00·18:40). 테슬라 하역 + 현대 선적."),
        ("1212", "g9", "12/12", "⑨ 12/12 하역", "낮(12:50·14:50·16:00) 하역 작업. 세이프티카 1~7번·작업차 포함.")]
OPK = {"load": "선적", "unload": "하역"}
mk = YOLO(str(ROOT / "count/models/marks_r3.pt")); rnd = random.Random(a.seed)
M = json.load(open(OUT / "items.json", encoding="utf-8")); have = {x["k"] for x in M["items"]}
new = []
for day, gid, dlab, gname, gdesc in DAYS:
    evs = []
    for jl in sorted((SRC / day).glob("*.jsonl")):
        seg = jl.stem.split("_")[-1]
        for r in map(json.loads, open(jl, encoding="utf-8")):
            crops = []
            for k, f in enumerate(r["files"]):
                im = cv2.imread(str(SRC / day / f))
                if im is None or im.shape[1] < a.minw: continue
                b = mk.predict(im, imgsz=640, conf=0.15, verbose=False)[0].boxes
                cf = b.conf.tolist(); amb = sum(1 for c in cf if c < 0.5)
                crops.append(dict(f=f, k=k, amb=amb, strong=sum(1 for c in cf if c >= 0.5), w=im.shape[1],
                                  pre=[[int(c), *bb] for c, p, bb in zip(b.cls.tolist(), cf, b.xyxy.tolist()) if p >= a.pre]))
            if crops: evs.append(dict(r=r, seg=seg, crops=crops))
    print(day, "events", len(evs), flush=True)
    # 차량마다 대표 크롭: 애매한 게 있으면 가장 애매한 것, 없으면 거리 섞어서 무작위
    for e in evs:
        am = [c for c in e["crops"] if c["amb"]]
        e["pick"] = max(am, key=lambda c: (c["amb"], c["w"])) if am else rnd.choice(e["crops"])
        e["cell"] = (e["r"]["decision"], e["r"]["op"], e["seg"])
    amb = [e for e in evs if e["pick"]["amb"]]; rnd.shuffle(amb)
    rest = [e for e in evs if not e["pick"]["amb"]]
    chosen = amb[:a.n // 2]
    cells = defaultdict(list)
    for e in rest + amb[a.n // 2:]: cells[e["cell"]].append(e)
    for v in cells.values(): rnd.shuffle(v)
    while len(chosen) < a.n and any(cells.values()):
        for c in sorted(cells):
            if cells[c] and len(chosen) < a.n: chosen.append(cells[c].pop())
    picks = [(e, e["pick"]) for e in chosen]
    if len(picks) < a.n:  # 차량이 모자라면 같은 차의 다른 거리 크롭
        for e in chosen:
            others = [c for c in e["crops"] if c is not e["pick"] and abs(c["k"] - e["pick"]["k"]) >= 3]
            if others and len(picks) < a.n: picks.append((e, rnd.choice(others)))
    picks.sort(key=lambda p: (p[0]["seg"], p[0]["r"]["frame"], p[1]["k"]))
    for e, c in picks:
        key = f"div/{Path(c['f']).stem}"
        if key in have: continue
        im = cv2.imread(str(SRC / day / c["f"])); H, W = im.shape[:2]; s = min(1, 720 / W)
        sm = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else im
        r = e["r"]; tag = " · 애매" if c["amb"] else ""
        new.append(dict(k=key, g=gid, w=sm.shape[1], h=sm.shape[0], s=round(s, 5), n=f"{dlab} {r['t']} {OPK.get(r['op'], r['op'])} · {c['k'] + 1}번째 크롭",
                        dir=r["op"], rs=f"{'화물' if r['decision'] == 'cargo' else '제외'} · {r['reason']} (영상 재생 판정){tag}",
                        b=[[cl, *[round(v * s) for v in bb]] for cl, *bb in c["pre"]], _im=sm))
    print(day, "picked", len(picks), "ambiguous", sum(1 for _, c in picks if c["amb"]),
          "exclude", sum(1 for e, _ in picks if e["r"]["decision"] != "cargo"), flush=True)
    if not any(g["id"] == gid for g in M["groups"]):
        M["groups"].append(dict(id=gid, name=gname, short="보이는 표식 전부 그리기 (애매한 것 위주)",
            desc=f"{gdesc} 차량당 1장, 배경·조명·거리를 섞고 rc-m3 가 애매하게(conf 0.15~0.5) 잡은 크롭을 절반쯤 넣었습니다. "
                 "번호판·경광등·창문 번호를 전부 그리고, 틀린 박스는 지워 주세요. 이름 끝 '애매' 표시 = rc-m3 가 헷갈린 크롭."))
c0 = 920 + len({x["c"] for x in M["items"] if x["c"] >= "c920"}); sh0 = 930 + len({x["sh"] for x in M["items"] if x["sh"] >= "sh/930"})
for i, x in enumerate(new): x["c"] = f"c{c0 + i // 50}"
for s0 in range(0, len(new), 12):
    grp = new[s0:s0 + 12]; Hs = sum(x["_im"].shape[0] for x in grp); sheet = np.zeros((Hs, 720, 3), np.uint8); y = 0; name = f"sh/{sh0 + s0 // 12:03d}.jpg"
    for x in grp:
        im = x.pop("_im"); sheet[y:y + im.shape[0], :im.shape[1]] = im; x.update(sh=name, sy=y, sH=Hs, sW=720); y += im.shape[0]
    cv2.imwrite(str(OUT / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 84])
M["items"] += new
json.dump(M, open(OUT / "items.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("added", len(new), "sheets", sorted({x["sh"] for x in new}))

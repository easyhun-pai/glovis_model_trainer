"""배포 엔진(count/deploy/app) 회귀 테스트 — QA 리뷰(2026-11-25) 지적 사항.  python count/scripts/test_deploy_core.py [--gpu]

  D1 재접속(reset_tracks) 뒤 같은 ByteTrack id 를 받은 새 차도 센다            (리뷰 HIGH-1)
  D2 RTSP 프레임이 몰려 들어와도 프레임 번호는 1씩 (칼만 보정이 과하게 안 감)    (HIGH-2)
     재접속 때만 끊긴 시간만큼 건너뜀
  D3 모양 급변 분리는 프레임 간격과 무관 (lost 후 벽면 박스로 재활성)           (MEDIUM-4)
  D4 폭 0 박스에서 0 나누기 없음                                              (LOW-7)
  D5 자정 넘김: 상태 갱신만으로 '오늘'이 바뀌고, 통과 날짜 기준으로 센다           (LOW-8)
  D6 [--gpu] 깨진 TensorRT 엔진 → PyTorch 로 넘어가고 엔진은 .bad 로 치움          (MEDIUM-3)
  D7 처리 fps 고정: 카메라 fps 중 정해진 비율만, 프레임 번호 기준으로 고른다.
     안 고른 프레임은 '버린 프레임'에 안 세고, 클립 버퍼에는 모두 들어간다
  D8 [ffmpeg 있으면] FFmpeg 디코더는 프레임 복제·버림을 끈다 (passthrough) — 끄지 않으면
     260818 s1 에서 21942장 중 61장이 어긋나 20분 뒤 이벤트 시각이 10초 넘게 밀렸다
  D9 통과 판정 입력(piece_tables, numpy)이 예전 pandas 경로(pieces_df → track_table)와 같다
     (300행 넘는 트랙 솎기 · 확정 조각 제외 · min_h 필터 · 조각 분리 · 조각 순서). ReplayGuard uint8 판정 = float32 판정
"""
import datetime as dt
import queue
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1] / "deploy" / "app"
sys.path.insert(0, str(APP))
import core  # noqa: E402
import ffdec  # noqa: E402
import count_live  # noqa: E402
import storage  # noqa: E402


def stub_counter():
    """모델 없이 판정 로직만 도는 Counter (리뷰어 재현 스크립트 기반)."""
    C = object.__new__(core.Counter)
    C.W, C.H, C.fps = 2560, 1440, 30.0
    C.min_h, C.split_x, C.edge_x = 150, 250, 40
    C.link_r, C.min_travel, C.occl_r = 300, 300, 800
    C.still, C.occl_min_dx = 2.0, 150
    C.max_gap, C.occl_gap, C.min_gap, C.dup_gap = 1.5, 1.0, 3.0, 0.6
    C.finalize, C.min_crops, C.grace = 0.7, 3, 0.5
    C.u_range, C.k, C.keep_crops = [-0.5, 1.1], 8, 24
    C.pad_x, C.pad_top = 0.06, 0.3
    C.LA, C.LB = np.array([1280., 0.]), np.array([1280., 1440.]); C.AB = C.LB - C.LA; C.ysign = 1
    C.on_event = C.on_decision = None

    class MW: q = queue.Queue()
    C.mw = MW(); C.rg = None
    C.raw = {}; C.consumed = set(); C.events = []; C.lock = threading.Lock()
    C.emitted = {}; C.pending = []; C.n_events = 0; C.last_fi = None; C.kalman_gap = False

    class Tr:
        def reset(self): pass

    class P: trackers = [Tr()]

    class D: predictor = P()
    C.det = D()
    return C


def drive(C, tid, f0, x0, vx, n=60):
    for i in range(n):
        f = f0 + i; x = x0 + vx * i
        rt = C.raw.get(tid) or C.raw.setdefault(tid, core.RawTrack(tid))
        if rt.pid(rt.k) in C.consumed and rt.rows: continue
        rt.add((f, 2, 0.9, x, 600, x + 500, 1000), C.split_x)
        C.evaluate(f)


def d1():
    C = stub_counter()
    drive(C, 1, 0, 300, 30); C.evaluate(10**6)
    n0 = len(C.events)
    C.reset_tracks()
    drive(C, 1, 2000, 300, 30); C.evaluate(10**7, flush=True)
    return n0, len(C.events)


def d2():
    # 지연 뒤 몰려 들어온 프레임: 도착 시각과 무관하게 +1
    seq, last, t_last = [], -1, None
    for now in [0.0, 0.033, 0.066, 0.4, 0.401, 0.402, 0.403, 0.5]:
        last = count_live.next_fi(last, False, now, t_last, 30.0); t_last = now; seq.append(last)
    burst_ok = seq == list(range(8))
    # 재접속: 3초 끊김 → 약 90 프레임 건너뜀, 다음부터 다시 +1
    j = count_live.next_fi(7, True, 3.5, 0.5, 30.0); k = count_live.next_fi(j, False, 3.53, 3.5, 30.0)
    return burst_ok, seq, j, k


def d3():
    rt = core.RawTrack(1)
    for f in range(10): rt.add((f, 2, 0.9, 300 + 40 * f, 600, 900 + 40 * f, 1050), 250)   # 차 (종횡비 1.33)
    for f in range(25, 29): rt.add((f, 2, 0.9, 270, 535, 1370, 785), 250)                 # 15프레임 lost 뒤 벽면 (4.4)
    return rt.piece


def d4():
    rt = core.RawTrack(1)
    try:
        rt.add((0, 2, 0.9, 100, 600, 100, 1000), 250); rt.add((1, 2, 0.9, 100, 600, 500, 1000), 250); return True
    except ZeroDivisionError:
        return False


def d5():
    tmp = Path(tempfile.mkdtemp())
    try:
        db = storage.EventDB(tmp / "c.db")
        m = object.__new__(storage.MediaWriter)
        m.db = db; m.cam = "cam"; m.lock = threading.Lock(); m.root = tmp; m.run_id = db.start_run(camera_id="cam")
        m.session = dict(load_cargo=0, unload_cargo=0, exclude=0); m.last = None
        m.day = dt.date.today() - dt.timedelta(days=1); m.today = dict(load_cargo=5, unload_cargo=5, exclude=5)  # 어제 누적이 남은 상태
        m.status(dict(running=True))
        rolled = m.day == dt.date.today() and m.today == dict(load_cargo=0, unload_cargo=0, exclude=0)
        # 어제 23:59:59 에 통과했는데 오늘 기록되는 차 → 오늘 누적에 넣지 않음
        yday = (dt.datetime.combine(dt.date.today(), dt.time()) - dt.timedelta(seconds=1)).timestamp()
        ev = dict(frame=0, op="load", decision="cargo", marks={}, n_crops=8, reason="", decided_wall=yday + 1, no=1)
        m.wall_of = lambda fr: yday; m.save_shot = m.save_clip = m.save_crop = False; m.log = lambda *a: None
        m.pending = []; m._csv = lambda *a: None
        m._record(ev)
        not_today = m.today["load_cargo"] == 0 and m.session["load_cargo"] == 1
        db.c.close()
        return rolled, not_today
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def d6():
    import torch
    if not torch.cuda.is_available(): return None
    import re
    import tensorrt
    tmp = Path(tempfile.mkdtemp())
    try:
        pt = tmp / "marks_r3.pt"; shutil.copy(Path(__file__).resolve().parents[1] / "models" / "marks_r3.pt", pt)
        gpu = re.sub(r"[^A-Za-z0-9]+", "", torch.cuda.get_device_name(0)); trtv = re.sub(r"[^0-9.]+", "", tensorrt.__version__.split("+")[0])
        bad = tmp / f"marks_r3_640_b8dyn_{gpu}_trt{trtv}.engine"; bad.write_bytes(b"not an engine" * 100)
        logs = []
        m, ok = core.load_model(str(pt), True, 640, batch=8, dynamic=True, log=logs.append, warm=[[np.zeros((480, 640, 3), np.uint8)]])
        return (not ok) and (not bad.exists()) and bad.with_suffix(".engine.bad").exists() and str(m.ckpt_path).endswith(".pt"), logs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def d7():
    """20fps 영상 60장, process_fps 10 → 30장 처리. 소비자가 느려 버린 프레임과 구분."""
    import cv2
    sel = [ffdec.FrameSelector(20, 14), ffdec.FrameSelector(15, 10), ffdec.FrameSelector(20, None), ffdec.FrameSelector(15, 30)]
    picks = [sum(s.take(i) for i in range(300)) for s in sel]
    sel_ok = picks == [210, 200, 300, 300] and ffdec.FrameSelector(20, 14).take(0)
    tmp = Path(tempfile.mkdtemp()); vid = tmp / "t.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
    for i in range(60): w.write(np.full((240, 320, 3), i * 4, np.uint8))
    w.release()

    class Buf:
        def __init__(self): self.n = 0
        def put(self, fi, img): self.n += 1
    st = count_live.Stream(str(vid), None, file_realtime=False, decoder="opencv", process_fps=10)
    st.buf = Buf(); st.go.set(); st.start(); got = []
    while True:
        try: x = st.get(2.0)
        except StopIteration: break
        if x is not None: got.append(x[0])
    st.join(5); shutil.rmtree(tmp, ignore_errors=True)
    fis_ok = all(f % 2 == 0 for f in got) and st.skipped == 30 and st.received == 60 and st.buf.n == 60
    no_drop_mix = st.dropped + len(got) == 30  # 처리 대상 30장 = 처리한 것 + 소비자가 늦어 버린 것
    return sel_ok and fis_ok and no_drop_mix, dict(picks=picks, processed=len(got), skipped=st.skipped, dropped=st.dropped, buffered=st.buf.n)


def d8():
    ff, _ = ffdec.ffmpeg_path()
    if ff is None: return None
    a = ffdec._passthrough_args(ff)
    return a[-1] == "passthrough", a


def d9():
    rng = np.random.default_rng(0); C = stub_counter()
    for tid in range(1, 9):
        rt = C.raw[tid] = core.RawTrack(tid); n = int(rng.integers(5, 700)); x = float(rng.uniform(0, 2000)); v = float(rng.choice([-30, 30]))
        for i in range(n):
            if rng.random() < 0.02: v = -v  # 방향 뒤집힘 → 조각 분리
            x += v + rng.normal(0, 3); h = float(rng.uniform(100, 400)); w = h * (3.5 if rng.random() < 0.01 else 1.6)  # 가끔 모양 급변
            rt.add((i * 2 + tid, 2, 0.9, x, 900 - h, x + w, 900.0), C.split_x)
    for rt in list(C.raw.values())[::3]: C.consumed.add(rt.pid(0))
    df = C.pieces_df(); T0 = core.track_table(df, C.min_h); a0 = set(int(t) for t in df.tid.unique())
    T1, a1 = C.piece_tables()
    same = list(T0) == list(T1) and a0 == a1 and all(
        all(np.array_equal(np.asarray(T0[k][f]), np.asarray(T1[k][f])) for f in ("f", "p", "x1", "f0", "f1", "v_end", "v_start")) for k in T0)
    # ReplayGuard: float32(예전) 과 uint8(지금) 결과 — 무작위 영상 + 같은 프레임 반복 구간
    class Old(core.ReplayGuard):
        def check(self, img):
            g = cv2.cvtColor(cv2.resize(img[::4, ::4], (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            mot = float(np.abs(g - self.prev).mean()) if self.prev is not None else 0.0
            match = False; m = min(self.cnt, self.n)
            if (mot > self.motion or self.on) and m > self.min_age:
                ages = np.arange(self.min_age, m + 1); idx = (self.cnt - ages) % self.n
                best = float(np.abs(self.Bf[idx] - g).mean((1, 2)).min())
                match = best < (self.abs if self.on else min(self.abs, self.rel * mot))
            if match:
                self.run += 1; self.miss = 0
                if not self.on and self.run >= self.k: self.on = True; self.segments += 1
            else:
                self.run = 0
                if self.on:
                    self.miss += 1
                    if self.miss >= 2: self.on = False
            self.prev = g; self.Bf[self.cnt % self.n] = g; self.cnt += 1
            return self.on
    import cv2
    base = [cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (0, 0), 3) for _ in range(40)]
    frames = [cv2.resize(np.roll(base[i % 40], i * 7, axis=1), (2560, 1440)) for i in range(120)]
    seq = frames[:80] + frames[60:75] + frames[80:]
    o = Old(10); o.Bf = np.zeros((o.n, 90, 160), np.float32); nw = core.ReplayGuard(10)
    r_old = [o.check(f) for f in seq]; r_new = [nw.check(f) for f in seq]
    return same and r_old == r_new and any(r_new), dict(pieces=len(T1), alive=len(a1), replay_frames=sum(r_new))


def d10():
    """도교 구간 제한: 선(세로, y 0~800) 구간 위를 지나는 차는 세고, 구간 끝 너머(u 1.05, u_range 안)를 지나는 차는 안 센다."""
    out = {}
    for seg in (0.0, 0.5):
        got = []
        for y2 in (600, 840):
            C = stub_counter(); C.LB = np.array([1280., 800.]); C.AB = C.LB - C.LA
            C.seg_frac, C.seg_frames, C.seg_window = seg, 3, 1.0
            for i in range(60):
                x = 300 + 30 * i; rt = C.raw.get(1) or C.raw.setdefault(1, core.RawTrack(1))
                rt.add((i, 2, 0.9, x, y2 - 400, x + 500, y2), C.split_x); C.evaluate(i)
            C.evaluate(10**6, flush=True); got.append(len(C.events))
        out[seg] = got
    return out == {0.0: [1, 1], 0.5: [1, 0]}, out


def d11():
    """처리 멈칫 중 통과: 선(x 1280) 앞에서 오던 차가 멈칫 직전에 끊김(선 뒤 조각 없음) / 멈칫 직후 선 뒤에서만 보임(선 앞 조각 없음).
    gap_extrap 켜면 각각 1대, 끄면 0대. 멈칫 없이 선 앞에서 그냥 사라진 차는 켜도 0대."""
    import collections
    def run_post(ext):  # 멈칫 직후 선 뒤에서만 보이는 차
        C = stub_counter(); C.pframes = collections.deque(maxlen=1000); C.seg_gap = 0.25
        C.gap_extrap, C.extrap_f, C.extrap_v, C.extrap_k, C.piece_cross = ext, 0, 0, 1.0, False
        for i in range(80):
            if 25 <= i < 50: continue
            C.pframes.append(i)
            x = 2100 - 30 * i
            if i >= 50:
                rt = C.raw.get(1) or C.raw.setdefault(1, core.RawTrack(1))
                rt.add((i, 2, 0.9, x - 250, 600, x + 250, 1000), C.split_x)
            C.evaluate(i)
        C.evaluate(10**6, flush=True); return len(C.events)
    def run_pre(ext, stall):
        C = stub_counter(); C.pframes = collections.deque(maxlen=1000); C.seg_gap = 0.25
        C.gap_extrap, C.extrap_f, C.extrap_v, C.extrap_k, C.piece_cross = ext, 0, 0, 1.0, False
        for i in range(80):
            if stall and 25 <= i < 50: continue
            C.pframes.append(i)
            x = 2100 - 30 * i  # i=24 에서 x 1380 (선 앞), 멈칫 동안 선을 넘음
            if i < 25:
                rt = C.raw.get(1) or C.raw.setdefault(1, core.RawTrack(1))
                rt.add((i, 2, 0.9, x - 250, 600, x + 250, 1000), C.split_x)
            C.evaluate(i)
        C.evaluate(10**6, flush=True); return len(C.events)
    out = dict(pre_off=run_pre(False, True), pre_on=run_pre(True, True), post_off=run_post(False), post_on=run_post(True), vanish_on=run_pre(True, False))
    return out == dict(pre_off=0, pre_on=1, post_off=0, post_on=1, vanish_on=0), out


def d12():
    """rc6 표식은 차와 같이 움직일 때만: 차가 x 400→1000 으로 가는 동안 크롭 4장.
    진짜 경광등(차 기준 같은 자리) → 남음 / 화면 고정 표지판(1300,452) → 빠짐 / 반대로 가는 다른 차 경광등 → 빠짐 / 차가 안 움직이면 비교할 수 없어 rc5 처럼 남김."""
    def D_of(mark):  # mark(i, bx1) → (gx, gy)
        D = []
        for i, bx1 in enumerate((400, 600, 800, 1000)):
            w = 700; gx, gy = mark(i, bx1)
            D.append((i, 1, 0.8, gx, gy, bx1, bx1 + w, w, (gx - bx1) / w, (gy - 460) / 600))
        return D
    own = D_of(lambda i, b: (b + 350, 440)); static = D_of(lambda i, b: (1300, 452)); other = D_of(lambda i, b: (1500 - 250 * i, 440))
    still = [(i, 1, 0.8, 750, 440, 400, 1100, 700, 0.5, -0.03) for i in range(4)]
    out = {k: len(core.moving_marks(D)) for k, D in dict(own=own, static=static, other=other, still=still).items()}
    return out == dict(own=4, static=0, other=0, still=4), out


def d13():
    """#400 순간이동: 선(x 1280) 왼쪽에 서 있던 넓은 박스가 12프레임 놓쳤다가 오른쪽에서 다시 잡힘 (같은 id).
    jump_split 끄면 그 점프로 선을 넘어 1대, 켜면 0대. 정상 차(30px/프레임)가 선 앞에서 14프레임 놓쳤다 이어 가면 켜도 1대."""
    def run(jump, ghost):
        C = stub_counter(); C.jump = (0.2 * C.fps, C.link_r, C.still) if jump else None
        for i in range(0, 120, 2):
            if ghost:
                if 24 < i < 36 or i > 60: C.evaluate(i); continue
                x = 900 if i <= 24 else 1700; box = (x - 300, 700, x + 300, 1000)
            else:
                if 20 < i < 34: C.evaluate(i); continue
                x = 400 + 30 * i; box = (x - 250, 600, x + 250, 1000)
            rt = C.raw.get(1) or C.raw.setdefault(1, core.RawTrack(1))
            rt.add((i, 2, 0.9, *box), C.split_x, C.jump)
            C.evaluate(i)
        C.evaluate(10**6, flush=True); return len(C.events)
    out = dict(ghost_off=run(False, True), ghost_on=run(True, True), car_off=run(False, False), car_on=run(True, False))
    return out == dict(ghost_off=1, ghost_on=0, car_off=1, car_on=1), out


if __name__ == "__main__":
    ok = True
    n0, n1 = d1(); r = (n0, n1) == (1, 2); ok &= r
    print(f"D1 재접속 뒤 같은 id 의 새 차도 셈: {r}  (재접속 전 {n0}대 → 후 {n1}대, 기대 1 → 2)")
    b, seq, j, k = d2(); r = b and 95 <= j <= 97 and k == j + 1; ok &= r
    print(f"D2 몰려 들어와도 +1, 재접속 땐 끊긴 시간만큼: {r}  ({seq}, 재접속 7→{j}, 다음 {k})")
    p = d3(); r = p == [0] * 10 + [1] * 4; ok &= r
    print(f"D3 15프레임 끊긴 뒤 벽면으로 넘어가도 분리: {r}  {p}")
    r = d4(); ok &= r
    print(f"D4 폭 0 박스 안전: {r}")
    rolled, nt = d5(); ok &= rolled and nt
    print(f"D5 자정 넘김 상태 갱신으로 '오늘' 초기화: {rolled} · 어제 통과 차는 오늘 누적 제외: {nt}")
    r, info = d7(); ok &= r
    print(f"D7 처리 fps 고정 (프레임 번호 기준 선택, 버린 프레임과 구분, 클립 버퍼는 전부): {r}  {info}")
    res = d8()
    if res is None: print("D8 ffmpeg 없음 — 건너뜀")
    else:
        r, args = res; ok &= r
        print(f"D8 FFmpeg 디코더 프레임 복제·버림 끔: {r}  {args}")
    r, info = d9(); ok &= r
    print(f"D9 통과 판정 입력 numpy 경로 = pandas 경로, 재전송 감지 uint8 = float32: {r}  {info}")
    r, info = d10(); ok &= r
    print(f"D10 도교 구간 제한 (구간 위 통과는 셈, 구간 끝 너머 통과는 안 셈, 끄면 둘 다 셈): {r}  {info}")
    r, info = d11(); ok &= r
    print(f"D11 처리 멈칫 중 통과 (멈칫 직전 끊김·직후 등장은 연장해서 셈, 멈칫 없이 사라진 차는 안 셈): {r}  {info}")
    r, info = d12(); ok &= r
    print(f"D12 표식은 차와 같이 움직일 때만 (화면 고정 표지판·엇갈린 차 경광등은 빠짐, 정지 차는 rc5 대로): {r}  {info}")
    r, info = d13(); ok &= r
    print(f"D13 놓쳤다 멀리서 다시 잡힌 박스는 새 조각 (#400 벽면 박스 점프는 안 셈, 놓쳤다 이어 가는 차는 셈): {r}  {info}")
    if "--gpu" in sys.argv:
        res = d6()
        if res is None: print("D6 GPU 없음 — 건너뜀")
        else:
            r, logs = res; ok &= r
            print(f"D6 깨진 TensorRT 엔진 → PyTorch + .bad 로 치움: {r}  ({logs[-1][:80] if logs else ''})")
    print("\n결과:", "통과" if ok else "실패"); sys.exit(0 if ok else 1)

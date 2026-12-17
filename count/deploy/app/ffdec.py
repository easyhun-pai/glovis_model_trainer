"""FFmpeg 하위 프로세스 디코더 (NVDEC 하드웨어 디코딩).

cv2.VideoCapture 와 같은 꼴(isOpened / read / grab / get / release)이라 그대로 바꿔 끼운다.
- 디코딩은 별도 프로세스(ffmpeg)에서 GPU 전용 디코더(NVDEC)로 → 이 프로세스의 CPU 와 Python GIL 을 쓰지 않는다.
- ffmpeg 는 NV12(1.5 바이트/픽셀)로 파이프에 보내고 여기서 cv2.cvtColor 로 BGR 로 바꾼다
  (BGR 로 받으면 파이프 양이 2배이고 ffmpeg 쪽 색 변환이 단일 스레드라 더 느림: 2560x1440 측정 13 ms vs 9 ms).
- NVDEC 을 못 쓰면(드라이버·코덱) ffmpeg 가 스스로 소프트웨어 디코딩으로 넘어간다.

측정(2026-11-30, RTX 2080 SUPER + i7-6800K, 2560x1440, 영상 4개): OpenCV 대비 CPU 53.5 → 52.0 ms/프레임, 처리 배율 1.80 → 1.83.
2560x1440 프레임을 CPU 메모리로 옮기고 색 변환하는 비용이 디코딩 자체보다 커서 거의 이득이 없다 → 기본은 OpenCV.
이득을 보려면 프레임을 GPU 메모리에 둔 채 탐지까지 가야 한다 (지금 구조 밖).
"""
import json
import os
import shutil
import subprocess
import threading
from collections import deque

import numpy as np

CAP_PROP_FPS, CAP_PROP_POS_MSEC, CAP_PROP_POS_FRAMES, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT = 5, 0, 1, 3, 4
_NOWIN = 0x08000000 if os.name == "nt" else 0  # Windows: 콘솔 창 안 띄움


def ffmpeg_path():
    return shutil.which("ffmpeg"), shutil.which("ffprobe")


_VER = {}


def _passthrough_args(ff):
    """프레임 복제·버림 끄기. rawvideo 출력은 기본이 고정 fps 라 ffmpeg 가 프레임을 복제·버려 번호가 어긋난다
    (260818 s1: 21942장 중 복제 19 · 버림 42 → 20분 뒤 이벤트 시각이 10초 넘게 밀림). ffmpeg 5.1 미만은 -vsync."""
    if ff not in _VER:
        try:
            out = subprocess.run([ff, "-hide_banner", "-version"], capture_output=True, timeout=10, creationflags=_NOWIN).stdout.decode(errors="replace")
            import re
            m = re.search(r"version (?:n)?(\d+)\.(\d+)", out); _VER[ff] = (int(m.group(1)), int(m.group(2))) if m else (99, 0)
        except Exception: _VER[ff] = (99, 0)
    return ["-fps_mode", "passthrough"] if _VER[ff] >= (5, 1) else ["-vsync", "passthrough"]


def probe(src, timeout=20):
    """(W, H, fps, codec) 또는 None."""
    _, fp = ffmpeg_path()
    if fp is None: return None
    cmd = [fp, "-v", "error"]
    if str(src).startswith("rtsp"): cmd += ["-rtsp_transport", "tcp"]
    cmd += ["-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,codec_name", "-of", "json", str(src)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, creationflags=_NOWIN)
        s = json.loads(r.stdout)["streams"][0]
    except Exception:
        return None

    def rate(x):
        try:
            n, d = x.split("/"); return float(n) / float(d) if float(d) else 0.0
        except Exception: return 0.0
    fps = rate(s.get("avg_frame_rate", "0/0")) or rate(s.get("r_frame_rate", "0/0"))
    return int(s["width"]), int(s["height"]), fps, s.get("codec_name")


class FFmpegCapture:
    def __init__(self, src, hwaccel="cuda", timeout=20):
        self.src = str(src); self.proc = None; self.n = 0; self.err = deque(maxlen=20)
        info = probe(self.src, timeout)
        ff, _ = ffmpeg_path()
        if info is None or ff is None: return
        self.W, self.H, self.fps, self.codec = info; self.nbytes = self.W * self.H * 3 // 2
        cmd = [ff, "-hide_banner", "-loglevel", "warning", "-nostdin"]
        if self.src.startswith("rtsp"): cmd += ["-rtsp_transport", "tcp"]
        if hwaccel: cmd += ["-hwaccel", hwaccel]
        cmd += ["-i", self.src, "-map", "0:v:0", "-an", "-sn", *_passthrough_args(ff), "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                     bufsize=0, creationflags=_NOWIN)
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in iter(self.proc.stderr.readline, b""):
            self.err.append(line.decode("utf-8", "replace").rstrip())

    def isOpened(self):
        return self.proc is not None and self.proc.poll() is None

    def _read_bytes(self):
        if self.proc is None: return None
        buf = bytearray(self.nbytes); mv = memoryview(buf); got = 0
        while got < self.nbytes:
            k = self.proc.stdout.readinto(mv[got:got + (1 << 20)])
            if not k: return None
            got += k
        return buf

    def read(self):
        b = self._read_bytes()
        if b is None: return False, None
        self.n += 1
        import cv2
        return True, cv2.cvtColor(np.frombuffer(b, np.uint8).reshape(self.H * 3 // 2, self.W), cv2.COLOR_YUV2BGR_NV12)

    def grab(self):
        ok = self._read_bytes() is not None
        if ok: self.n += 1
        return ok

    def get(self, prop):
        if self.proc is None: return 0.0
        if prop == CAP_PROP_FPS: return self.fps
        if prop == CAP_PROP_POS_FRAMES: return float(self.n)
        if prop == CAP_PROP_POS_MSEC: return (self.n - 1) * 1000.0 / self.fps if self.fps else 0.0  # 고정 fps 가정 (파일 시험용)
        if prop == CAP_PROP_FRAME_WIDTH: return float(self.W)
        if prop == CAP_PROP_FRAME_HEIGHT: return float(self.H)
        return 0.0

    def release(self):
        if self.proc is None: return
        try: self.proc.kill(); self.proc.wait(5)
        except Exception: pass
        for f in (self.proc.stdout, self.proc.stderr):
            try: f.close()
            except Exception: pass
        self.proc = None

    def used_hw(self):
        """ffmpeg 가 하드웨어 디코딩 실패를 알렸으면 False (경고 로그 기준, 대략)."""
        return not any("hwaccel" in e.lower() and ("fail" in e.lower() or "error" in e.lower()) for e in self.err)


def open_capture(src, decoder="auto", log=print):
    """decoder: auto(ffmpeg 있으면 NVDEC, 없으면 OpenCV) / ffmpeg / ffmpeg-cpu / opencv.
    (cap, 이름). 실패하면 (None, 이름)."""
    import cv2
    if decoder in ("auto", "ffmpeg", "ffmpeg-cpu") and not str(src).isdigit():
        if ffmpeg_path()[0] is not None:
            cap = FFmpegCapture(src, hwaccel=None if decoder == "ffmpeg-cpu" else "cuda")
            if cap.isOpened(): return cap, ("ffmpeg-cpu" if decoder == "ffmpeg-cpu" else "ffmpeg-nvdec")
            cap.release()
            if decoder != "auto": return None, decoder
            log("FFmpeg 디코더를 열 수 없어 OpenCV 로 받습니다")
        elif decoder != "auto":
            log("ffmpeg 가 설치돼 있지 않습니다 (PATH)"); return None, decoder
    s = int(src) if str(src).isdigit() else src
    if isinstance(s, str) and "://" in s and hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):  # 네트워크 스트림: 열기 10초·읽기 5초 제한 (멈춘 채 대기 방지, 현장 [vincode] stall 패치)
        cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    else:
        cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG) if isinstance(s, str) else cv2.VideoCapture(s)
    return (cap if cap.isOpened() else None), "opencv"


class FrameSelector:
    """처리 fps 고정: 카메라 fps 의 프레임 번호 fi 중 process_fps 비율만 고른다 (fi 기준이라 결정적·재현 가능).
    process_fps 가 없거나 카메라 fps 이상이면 전부 고른다."""
    def __init__(self, fps, process_fps):
        self.step = (fps / process_fps) if (process_fps and fps and process_fps < fps) else 1.0
        self.last = None

    def take(self, fi):
        if self.step <= 1.0: return True
        k = int(fi // self.step)
        if k == self.last: return False
        self.last = k; return True

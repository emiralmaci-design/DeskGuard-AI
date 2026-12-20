"""DeskGuard AI - Face ID ve el jestleri ile masa basi guvenlik asistani."""

import argparse
import ctypes
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from ctypes import wintypes
from dataclasses import dataclass, field

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
import pystray
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

OWNER_MODEL_PATH = os.path.join(MODELS_DIR, "owner_face.npz")
YUNET_MODEL_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
BLAZE_MODEL_PATH = os.path.join(MODELS_DIR, "blaze_face_short_range.tflite")
GESTURE_MODEL_PATH = os.path.join(MODELS_DIR, "gesture_recognizer.task")
LANDMARKER_MODEL_PATH = os.path.join(MODELS_DIR, "face_landmarker.task")
LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

LOG_PATH = os.path.join(BASE_DIR, "deskguard.log")
ENROLL_REQUEST_PATH = os.path.join(BASE_DIR, "enroll.request")
MUTEX_NAME = "DeskGuardAI.SingleInstance.v1"

YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

PREVIEW_WINDOW = "DeskGuard AI - Canli Onizleme"
ENROLL_WINDOW = "DeskGuard AI - Face ID Kaydi"

STRANGER_FRAMES_TO_LOCK = 10
STRANGER_SECONDS_TO_LOCK = 1.5
RECENT_OWNER_WINDOW = 12.0
IDENTITY_EVAL_INTERVAL = 0.12
GAZE_PAUSE_DELAY = 0.9

COL_PANEL = (10, 16, 30, 178)
COL_PANEL_EDGE = (130, 180, 255, 30)
COL_DARK = (8, 12, 22)
COL_WHITE = (240, 246, 255)
COL_MUTED = (150, 166, 190)
COL_ACCENT = (56, 205, 255)
COL_GREEN = (52, 211, 120)
COL_AMBER = (250, 176, 5)
COL_RED = (244, 80, 80)
COL_SKY = (96, 165, 250)

GESTURE_UI = {
    "PINCH": ("ÇİMDİK · TUT", "Pencereyi havada sürükle", COL_AMBER),
    "FIST": ("YUMRUK", "El savurmaya hazır", COL_AMBER),
    "OPEN": ("AÇIK EL", "Savur: Yasla/Tam Ekran · Tut: Medya", COL_ACCENT),
    "ONE": ("1 PARMAK", "Masaüstü 1", COL_SKY),
    "TWO": ("2 PARMAK", "Masaüstü 2", COL_SKY),
    "THREE": ("3 PARMAK", "Masaüstü 3", COL_SKY),
    "FOUR": ("4 PARMAK", "Görev Görünümü (Win+Tab)", COL_ACCENT),
    "SHAKA": ("SHAKA 🤙", "Masaüstünü Göster (Win+D)", COL_GREEN),
    "THUMB_UP": ("BAŞPARMAK YUKARI", "Sayfa yukarı kayıyor", COL_GREEN),
    "THUMB_DOWN": ("BAŞPARMAK AŞAĞI", "Sayfa aşağı kayıyor", COL_GREEN),
    "NONE": ("STARK SENSÖR", "Komut bekleniyor", COL_MUTED),
}

HOLD_ACTIONS = {
    "OPEN": ("play_pause", 1.15),
    "ONE": ("desktop_1", 0.70),
    "TWO": ("desktop_2", 0.70),
    "THREE": ("desktop_3", 0.70),
    "FOUR": ("task_view", 0.65),
    "SHAKA": ("show_desktop", 0.65),
}
ACTION_COOLDOWN = {
    "lock": 2.5,
    "play_pause": 1.3,
    "desktop_1": 1.3,
    "desktop_2": 1.3,
    "desktop_3": 1.3,
    "task_view": 1.5,
    "show_desktop": 1.5,
}

log = logging.getLogger("deskguard")


def setup_logging() -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    try:
        fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass
    if sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


def acquire_instance_mutex():
    handle = _kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        return None
    if ctypes.get_last_error() == 183:
        _kernel32.CloseHandle(handle)
        return None
    return handle


def show_message(title: str, text: str, flags: int = 0x40) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(None, text, title, flags)
    except Exception:
        pass


_ULONG_PTR = ctypes.c_size_t


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_INPUT_KEYBOARD = 1
_INPUT_MOUSE = 0
_KEYEVENTF_KEYUP = 0x0002
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_ABSOLUTE = 0x8000


def _mouse_move_abs(x: int, y: int) -> None:
    sw = max(1, _user32.GetSystemMetrics(0) - 1)
    sh = max(1, _user32.GetSystemMetrics(1) - 1)
    ax = int(max(0, min(65535, round(x * 65535 / sw))))
    ay = int(max(0, min(65535, round(y * 65535 / sh))))
    inp = _INPUT()
    inp.type = _INPUT_MOUSE
    inp.mi = _MOUSEINPUT(ax, ay, 0, _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, 0, 0)
    _send_inputs([inp])


def _mouse_left(down: bool) -> None:
    inp = _INPUT()
    inp.type = _INPUT_MOUSE
    inp.mi = _MOUSEINPUT(0, 0, 0, _MOUSEEVENTF_LEFTDOWN if down else _MOUSEEVENTF_LEFTUP, 0, 0)
    _send_inputs([inp])


def _find_target_window():
    hwnd = _user32.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(256)
    if hwnd:
        _user32.GetWindowTextW(hwnd, buf, 256)
        if "DeskGuard AI" not in buf.value and _user32.IsWindowVisible(hwnd):
            return hwnd
    # Onizleme penceresi seciliyse arkasindaki ilk gorunur pencereyi bul
    cur = _user32.GetTopWindow(None)
    GW_HWNDNEXT = 2
    while cur:
        if _user32.IsWindowVisible(cur):
            _user32.GetWindowTextW(cur, buf, 256)
            title = buf.value.strip()
            if title and "DeskGuard AI" not in title and title != "Program Manager":
                r = wintypes.RECT()
                if _user32.GetWindowRect(cur, ctypes.byref(r)) and (r.right - r.left) > 150 and (r.bottom - r.top) > 100:
                    return cur
        cur = _user32.GetWindow(cur, GW_HWNDNEXT)
    return hwnd


def grab_top_window_bar() -> tuple[int, int] | None:
    hwnd = _find_target_window()
    if not hwnd:
        return None
    try:
        _user32.SetForegroundWindow(hwnd)
    except Exception:
        pass
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w < 120 or h < 80:
        return None
    gx = rect.left + w // 2
    gy = max(6, rect.top + 14)
    _mouse_move_abs(gx, gy)
    time.sleep(0.02)
    _mouse_left(True)
    time.sleep(0.02)
    return gx, gy

VK_LWIN = 0x5B
VK_TAB = 0x09
VK_D = 0x44
VK_CONTROL = 0x11
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_UP = 0x26
VK_DOWN = 0x28
VK_VOLUME_MUTE = 0xAD
VK_MEDIA_PLAY_PAUSE = 0xB3

_user32 = ctypes.windll.user32


def _key_input(vk: int, up: bool = False) -> _INPUT:
    inp = _INPUT()
    inp.type = _INPUT_KEYBOARD
    inp.ki = _KEYBDINPUT(vk, 0, _KEYEVENTF_KEYUP if up else 0, 0, 0)
    return inp


def _send_inputs(inputs) -> None:
    if not inputs:
        return
    arr = (_INPUT * len(inputs))(*inputs)
    _user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(_INPUT))


def _combo(vks, repeat: int = 1, delay: float = 0.03) -> None:
    """Presses a key combination `repeat` times with tiny pauses (e.g. Win+Ctrl+Left)."""
    for _ in range(max(1, repeat)):
        seq = [_key_input(v) for v in vks]
        seq += [_key_input(v, up=True) for v in reversed(vks)]
        _send_inputs(seq)
        time.sleep(delay)


def lock_windows() -> None:
    try:
        _user32.LockWorkStation()
    except Exception:
        log.exception("Kilit hatasi")


def toggle_mute() -> None:
    try:
        _combo([VK_VOLUME_MUTE])
    except Exception:
        log.exception("Ses kapatma hatasi")


def toggle_media_play_pause() -> None:
    try:
        _combo([VK_MEDIA_PLAY_PAUSE])
    except Exception:
        log.exception("Medya tusu hatasi")


def scroll_page(up: bool, amount: int = 150) -> None:
    try:
        inp = _INPUT()
        inp.type = _INPUT_MOUSE
        data = (amount if up else -amount) & 0xFFFFFFFF
        inp.mi = _MOUSEINPUT(0, 0, wintypes.DWORD(data), _MOUSEEVENTF_WHEEL, 0, 0)
        _send_inputs([inp])
    except Exception:
        log.exception("Kaydirma hatasi")


def switch_to_desktop(n: int) -> None:
    """Switches to Windows Virtual Desktop n (1-based, up to 9) reliably."""
    try:
        n = max(1, min(9, int(n)))
        _combo([VK_LWIN, VK_CONTROL, VK_LEFT], repeat=8, delay=0.02)
        if n > 1:
            _combo([VK_LWIN, VK_CONTROL, VK_RIGHT], repeat=n - 1, delay=0.04)
    except Exception:
        log.exception("Masaustu gecis hatasi")


def set_monitor_power(on: bool) -> None:
    HWND_BROADCAST = 0xFFFF
    WM_SYSCOMMAND = 0x0112
    SC_MONITORPOWER = 0xF170
    state = -1 if on else 2
    try:
        _user32.SendMessageW(HWND_BROADCAST, WM_SYSCOMMAND, SC_MONITORPOWER, state)
    except Exception:
        log.exception("Monutor gucu hatasi")
    if on:
        try:
            _user32.mouse_event(0x0001, 1, 1, 0, 0)
            _user32.mouse_event(0x0001, -1, -1, 0, 0)
        except Exception:
            pass


_kernel32_gdi = ctypes.windll.user32


def is_fullscreen_active() -> bool:
    try:
        hwnd = _kernel32_gdi.GetForegroundWindow()
        if not hwnd:
            return False
        rect = wintypes.RECT()
        if not _kernel32_gdi.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        sw = _kernel32_gdi.GetSystemMetrics(0)
        sh = _kernel32_gdi.GetSystemMetrics(1)
        return rect.left <= 0 and rect.top <= 0 and rect.right >= sw and rect.bottom >= sh
    except Exception:
        return False


def read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _u8_buffer(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.uint8)


def _empty_u8() -> np.ndarray:
    return np.empty(0, dtype=np.uint8)


def download_file_safely(url: str, dest_path: str, min_bytes: int, label: str) -> bool:
    import urllib.request

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".tmp"
    log.info("Indiriliyor: %s ...", label)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        if os.path.getsize(tmp_path) < min_bytes:
            raise RuntimeError("Indirilen dosya beklenenden kucuk / bozuk.")
        os.replace(tmp_path, dest_path)
        log.info("Indirildi -> %s", dest_path)
        return True
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        log.warning("%s indirilemedi: %s", label, exc)
        return False


class FaceEngine:
    """YuNet + SFace with in-memory buffers; falls back to MediaPipe BlazeFace."""

    def __init__(self):
        self.detector = None
        self.recognizer = None
        self.fallback = None
        self.landmarker = None
        self.deep_ok = False

    def ensure(self) -> bool:
        self._load_landmarker()
        if self.detector is not None and self.recognizer is not None:
            self.deep_ok = True
            return True
        self._load_deep()
        if self.detector is not None and self.recognizer is not None:
            self.deep_ok = True
            return True
        self._load_fallback()
        return False

    def _load_landmarker(self) -> None:
        if self.landmarker is not None:
            return
        if not os.path.exists(LANDMARKER_MODEL_PATH) or os.path.getsize(LANDMARKER_MODEL_PATH) < 1_000_000:
            download_file_safely(LANDMARKER_URL, LANDMARKER_MODEL_PATH, 1_000_000, "MediaPipe 478-nokta yuz haritasi")
        if not os.path.exists(LANDMARKER_MODEL_PATH):
            return
        try:
            opts = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=read_file_bytes(LANDMARKER_MODEL_PATH)
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=3,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.68,
            )
            self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
            log.info("478 noktalı 3D goz/yuz haritasi hazir (FaceLandmarker).")
        except Exception:
            log.warning("FaceLandmarker yuklenemedi", exc_info=True)

    def _load_deep(self) -> None:
        specs = [
            (YUNET_MODEL_PATH, YUNET_URL, 200_000, "YuNet yuz algilama modeli"),
            (SFACE_MODEL_PATH, SFACE_URL, 30_000_000, "SFace yuz tanima modeli"),
        ]
        for path, url, min_size, label in specs:
            if not os.path.exists(path) or os.path.getsize(path) < min_size:
                if not download_file_safely(url, path, min_size, label):
                    return
        for attempt in range(2):
            try:
                yunet = _u8_buffer(read_file_bytes(YUNET_MODEL_PATH))
                sface = _u8_buffer(read_file_bytes(SFACE_MODEL_PATH))
                self.detector = cv2.FaceDetectorYN.create(
                    "onnx", yunet, _empty_u8(), (320, 320), 0.7, 0.3, 5000
                )
                self.recognizer = cv2.FaceRecognizerSF.create(
                    "onnx", sface, _empty_u8()
                )
                log.info("Face ID motoru hazir (YuNet + SFace).")
                return
            except cv2.error as exc:
                log.warning("ONNX modeli yuklenemedi (%s); yeniden indiriliyor...", exc)
                if attempt == 0:
                    for path, url, min_size, label in specs:
                        if os.path.exists(path):
                            try:
                                os.remove(path)
                            except OSError:
                                pass
                        download_file_safely(url, path, min_size, label)

    def _load_fallback(self) -> None:
        if self.fallback is not None or not os.path.exists(BLAZE_MODEL_PATH):
            return
        try:
            opts = mp.tasks.vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=read_file_bytes(BLAZE_MODEL_PATH)
                ),
                min_detection_confidence=0.35,
            )
            self.fallback = mp.tasks.vision.FaceDetector.create_from_options(opts)
            log.info("Yedek yuz algilayici hazir (BlazeFace).")
        except Exception:
            log.exception("Yedek yuz algilayici yuklenemedi")

    def detect(self, frame, use_fallback: bool = False) -> list["FaceDetection"]:
        h, w = frame.shape[:2]
        if not use_fallback and self.detector is not None:
            try:
                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(frame)
                out = []
                if faces is not None:
                    for row in faces:
                        out.append(
                            FaceDetection(
                                int(row[0]), int(row[1]), int(row[2]), int(row[3]), np.array(row)
                            )
                        )
                if out and self.landmarker is not None:
                    try:
                        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        lres = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                        for lms in (lres.face_landmarks or []):
                            xs = [p.x * w for p in lms]
                            ys = [p.y * h for p in lms]
                            cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
                            best_fd = min(
                                out,
                                key=lambda f: math.hypot((f.x + f.w * 0.5) - cx, (f.y + f.h * 0.5) - cy),
                            )
                            if abs((best_fd.x + best_fd.w * 0.5) - cx) < best_fd.w * 0.6:
                                best_fd.landmarks = lms
                    except Exception:
                        pass
                return out
            except cv2.error:
                log.debug("YuNet kare hatasi", exc_info=True)
                return []
        if self.fallback is not None:
            try:
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = self.fallback.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                out = []
                for det in res.detections:
                    b = det.bounding_box
                    out.append(
                        FaceDetection(b.origin_x, b.origin_y, b.width, b.height, None)
                    )
                return out
            except Exception:
                log.debug("BlazeFace kare hatasi", exc_info=True)
        return []

    def close(self) -> None:
        if self.fallback is not None:
            try:
                self.fallback.close()
            except Exception:
                pass


@dataclass
class FaceDetection:
    x: int
    y: int
    w: int
    h: int
    row: np.ndarray | None = None
    landmarks: list | None = None

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def head_pose(row: np.ndarray) -> tuple[float, float]:
    """Yaw (positive = head turned to the user's left in mirrored view) and pitch ratio."""
    rx, ry = float(row[4]), float(row[5])
    lx, ly = float(row[6]), float(row[7])
    nx, ny = float(row[8]), float(row[9])
    rmy, lmy = float(row[11]), float(row[13])

    eye_span = max(abs(lx - rx), 1.0)
    eye_mid_x = 0.5 * (lx + rx)
    eye_mid_y = 0.5 * (ly + ry)
    mouth_mid_y = 0.5 * (lmy + rmy)

    yaw = (nx - eye_mid_x) / eye_span
    face_v_span = max(abs(mouth_mid_y - eye_mid_y), 1.0)
    pitch = (ny - eye_mid_y) / face_v_span
    return yaw, pitch


def face_is_partial(fd: FaceDetection, frame_w: int, frame_h: int) -> bool:
    min_side = max(64.0, frame_w * 0.06)
    if fd.w < min_side or fd.h < min_side:
        return True
    m = 6.0
    return (
        fd.x <= m
        or fd.y <= m
        or (fd.x + fd.w) >= (frame_w - m)
        or (fd.y + fd.h) >= (frame_h - m)
    )


def load_owner_embeddings() -> tuple[np.ndarray, np.ndarray | None] | None:
    if not os.path.exists(OWNER_MODEL_PATH):
        return None
    try:
        with np.load(OWNER_MODEL_PATH) as data:
            embs = np.asarray(data["embeddings"], dtype=np.float32)
            gembs = np.asarray(data["geom_embeddings"], dtype=np.float32) if "geom_embeddings" in data else None
        if embs.ndim >= 2:
            embs = embs.reshape(len(embs), -1)
        if embs.ndim == 2 and len(embs) > 0:
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms[norms < 1e-9] = 1.0
            embs = (embs / norms).astype(np.float32)
            if gembs is not None and gembs.ndim == 2 and len(gembs) > 0:
                gnorms = np.linalg.norm(gembs, axis=1, keepdims=True)
                gnorms[gnorms < 1e-9] = 1.0
                gembs = (gembs / gnorms).astype(np.float32)
            else:
                gembs = None
            return embs, gembs
    except Exception:
        log.exception("Yuz profili okunamadi")
    return None


class IdentityTracker:
    """Temporal smoothing + hysteresis so OWNER/STRANGER labels never flicker."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.ema: float | None = None
        self.state = "STRANGER"
        self.owner_streak = 0
        self.stranger_streak = 0
        self.last_update = 0.0

    def reset(self) -> None:
        self.ema = None
        self.state = "STRANGER"
        self.owner_streak = 0
        self.stranger_streak = 0

    def update(self, raw_status: str, score: float, now: float) -> str:
        if raw_status in ("PARTIAL", "PROFILE"):
            return self.state
        if self.ema is None:
            self.ema = score
        else:
            gap = now - self.last_update
            alpha = 0.55 if gap > 0.5 else 0.3
            self.ema = (1.0 - alpha) * self.ema + alpha * score
        self.last_update = now

        if self.state == "OWNER":
            if self.ema < self.threshold - 0.1:
                self.stranger_streak += 1
                self.owner_streak = 0
                if self.stranger_streak >= 3:
                    self.state = "STRANGER"
            else:
                self.stranger_streak = 0
        else:
            if self.ema >= self.threshold:
                self.owner_streak += 1
                self.stranger_streak = 0
                if self.owner_streak >= 2:
                    self.state = "OWNER"
            else:
                self.owner_streak = 0
        return self.state


_EYE_IDX = [33, 133, 160, 159, 158, 144, 145, 153, 362, 263, 387, 386, 385, 373, 374, 380, 468, 473]
_KEY_IDX = [
    33, 133, 159, 145, 362, 263, 386, 374,  # Goz kapaklari ve koseleri
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,  # Kas kemerleri
    168, 6, 197, 195, 5, 4, 1, 98, 327,  # Burun koprusu ve kanatlari
    61, 291, 13, 14, 152, 234, 454, 10,  # Dudak, cene ucu, elmacik ve alin
]


def extract_eye_face_geometry(landmarks) -> np.ndarray | None:
    if not landmarks or len(landmarks) < 468:
        return None
    pts = np.array([[landmarks[i].x, landmarks[i].y, getattr(landmarks[i], "z", 0.0)] for i in _KEY_IDX], dtype=np.float32)
    # Goz arasi mesafe ile olcek ve poz normalizasyonu (Apple Face ID tarzi)
    left_eye = np.array([landmarks[33].x, landmarks[33].y, getattr(landmarks[33], "z", 0.0)], dtype=np.float32)
    right_eye = np.array([landmarks[263].x, landmarks[263].y, getattr(landmarks[263], "z", 0.0)], dtype=np.float32)
    eye_center = 0.5 * (left_eye + right_eye)
    iod = float(np.linalg.norm(right_eye - left_eye))
    if iod < 1e-5:
        return None
    norm_pts = (pts - eye_center) / iod
    # Goz oranlari (goz genisligi, goz acikligi, kas-goz mesafesi, burun-goz orani)
    l_w = np.linalg.norm(norm_pts[1] - norm_pts[0])
    l_h = np.linalg.norm(norm_pts[2] - norm_pts[3])
    r_w = np.linalg.norm(norm_pts[5] - norm_pts[4])
    r_h = np.linalg.norm(norm_pts[6] - norm_pts[7])
    ratios = np.array([l_h / max(l_w, 1e-4), r_h / max(r_w, 1e-4), l_w / max(r_w, 1e-4)], dtype=np.float32)
    vec = np.concatenate([norm_pts.reshape(-1), ratios * 2.0])
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 1e-9 else None


def eyes_open_attention(landmarks) -> bool:
    if not landmarks or len(landmarks) < 468:
        return True
    l_w = math.hypot(landmarks[133].x - landmarks[33].x, landmarks[133].y - landmarks[33].y)
    l_h = math.hypot(landmarks[159].x - landmarks[145].x, landmarks[159].y - landmarks[145].y)
    r_w = math.hypot(landmarks[263].x - landmarks[362].x, landmarks[263].y - landmarks[362].y)
    r_h = math.hypot(landmarks[386].x - landmarks[374].x, landmarks[386].y - landmarks[374].y)
    ear = 0.5 * ((l_h / max(l_w, 1e-5)) + (r_h / max(r_w, 1e-5)))
    return ear >= 0.14


_FACE_WIRE_EDGES = [
    # Kas ve alin hatlari
    (10, 67), (67, 103), (103, 54), (54, 21), (21, 162), (162, 127), (127, 234),
    (10, 297), (297, 332), (332, 284), (284, 251), (251, 389), (389, 356), (356, 454),
    # Cene ve yanak konturu
    (234, 93), (93, 132), (132, 58), (58, 172), (172, 136), (136, 150), (150, 149), (149, 176), (176, 148), (148, 152),
    (454, 323), (323, 361), (361, 288), (288, 397), (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
    # Burun koprusu ve kanat ucgenleri
    (168, 6), (6, 197), (197, 195), (195, 5), (5, 4), (4, 1), (1, 98), (1, 327), (98, 4), (327, 4),
    (168, 133), (168, 362), (6, 133), (6, 362), (4, 133), (4, 362),
    # Sol goz ve kas ucgenleri
    (33, 160), (160, 159), (159, 158), (158, 133), (133, 153), (153, 145), (145, 144), (144, 33),
    (70, 63), (63, 105), (105, 66), (66, 107), (70, 33), (105, 159), (107, 133),
    # Sag goz ve kas ucgenleri
    (362, 385), (385, 386), (386, 387), (387, 263), (263, 373), (373, 374), (374, 380), (380, 362),
    (336, 296), (296, 334), (334, 293), (293, 300), (336, 362), (334, 386), (300, 263),
    # Elmacik - dudak - cene biyometrik baglantilari
    (234, 33), (234, 98), (234, 61), (454, 263), (454, 327), (454, 291),
    (61, 13), (13, 291), (291, 14), (14, 61), (61, 152), (291, 152), (98, 61), (327, 291),
]


def fd_hud_points(fd: FaceDetection, w: int, h: int):
    if not fd.landmarks or len(fd.landmarks) < 468:
        return None, None, None, None
    lms = fd.landmarks
    n_lm = len(lms)
    mesh = [(int(lms[i].x * w), int(lms[i].y * h)) for i in _KEY_IDX if i < n_lm]
    eyes = [(int(lms[i].x * w), int(lms[i].y * h)) for i in _EYE_IDX if i < n_lm]
    lines = []
    for a, b in _FACE_WIRE_EDGES:
        if a < n_lm and b < n_lm:
            lines.append(((int(lms[a].x * w), int(lms[a].y * h)), (int(lms[b].x * w), int(lms[b].y * h))))
    iris = []
    for idx in (468, 473):
        if idx < n_lm:
            iris.append((int(lms[idx].x * w), int(lms[idx].y * h)))
    return mesh, eyes, lines, iris


def evaluate_face_identity(
    frame,
    fd: FaceDetection,
    recognizer,
    embeddings: np.ndarray,
    threshold: float,
    geom_embeddings: np.ndarray | None = None,
) -> tuple[str, float, str]:
    h, w = frame.shape[:2]
    if face_is_partial(fd, w, h) or fd.row is None:
        return "PARTIAL", 0.0, "KISMI YÜZ"
    try:
        yaw, _ = head_pose(fd.row)
    except Exception:
        return "PARTIAL", 0.0, "KISMI YÜZ"
    if abs(yaw) > 0.56:
        return "PROFILE", 0.0, "YAN PROFİL"
    try:
        aligned = recognizer.alignCrop(frame, fd.row)
        feat = np.asarray(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
    except cv2.error:
        return "PARTIAL", 0.0, "KISMI YÜZ"
    norm = float(np.linalg.norm(feat))
    if norm < 1e-9:
        return "PARTIAL", 0.0, "KISMI YÜZ"
    feat = feat / norm
    sims = embeddings @ feat
    top = np.sort(sims)[-3:]
    sface_score = float(np.mean(top))
    best = sface_score
    if geom_embeddings is not None and len(geom_embeddings) > 0 and fd.landmarks is not None:
        if not eyes_open_attention(fd.landmarks):
            return "UNCERTAIN", 0.0, "GÖZLERİ AÇIN"
        gvec = extract_eye_face_geometry(fd.landmarks)
        if gvec is not None and gvec.shape[0] == geom_embeddings.shape[1]:
            gsims = geom_embeddings @ gvec
            gtop = float(np.mean(np.sort(gsims)[-3:]))
            # %65 derin yuz + %35 3D goz/yuz nokta geometrisi
            best = 0.65 * sface_score + 0.35 * max(0.0, (gtop - 0.85) / 0.15)
    pct = int(round(best * 100))
    if best >= threshold:
        return "OWNER", best, f"SAHİP %{pct}"
    if best >= threshold - 0.07:
        return "UNCERTAIN", best, f"KONTROL %{pct}"
    return "STRANGER", best, f"YABANCI %{pct}"


@dataclass
class HandInfo:
    landmarks: list
    world: list | None
    mp_name: str
    mp_score: float
    fingers: dict[str, bool]
    four_count: int
    thumb_ext: bool
    thumb_up: bool
    thumb_down: bool
    scale: float
    pinch_ratio: float = 1.0
    kind: str = "NONE"

    @property
    def order(self) -> list[bool]:
        return [
            self.thumb_ext,
            self.fingers["index"],
            self.fingers["middle"],
            self.fingers["ring"],
            self.fingers["pinky"],
        ]


def analyze_hand(landmarks, world, mp_name: str = "", mp_score: float = 0.0) -> HandInfo:
    seq = world if world else landmarks

    def xyz(i):
        p = seq[i]
        return p.x, p.y, getattr(p, "z", 0.0)

    def dist(a: int, b: int) -> float:
        ax, ay, az = xyz(a)
        bx, by, bz = xyz(b)
        return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)

    def angle(a: int, b: int, c: int) -> float:
        ax, ay, az = xyz(a)
        bx, by, bz = xyz(b)
        cx, cy, cz = xyz(c)
        v1 = (ax - bx, ay - by, az - bz)
        v2 = (cx - bx, cy - by, cz - bz)
        n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
        n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
        if n1 < 1e-9 or n2 < 1e-9:
            return 0.0
        cosv = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosv))))

    scale = max(dist(0, 9), 1e-9)
    fingers: dict[str, bool] = {}
    for name, mcp, pip, tip in (
        ("index", 5, 6, 8),
        ("middle", 9, 10, 12),
        ("ring", 13, 14, 16),
        ("pinky", 17, 18, 20),
    ):
        straight = angle(mcp, pip, tip) >= 140.0
        far = dist(tip, 0) > dist(pip, 0) * 1.08
        fingers[name] = bool(straight and far)

    thumb_straight = angle(1, 2, 3) >= 140.0 and angle(2, 3, 4) >= 135.0
    thumb_abd = dist(4, 17) > dist(2, 17) * 1.30
    thumb_ext = bool(thumb_straight and thumb_abd)

    tx, ty = landmarks[4].x, landmarks[4].y
    wx, wy = landmarks[0].x, landmarks[0].y
    sx = math.hypot(landmarks[9].x - wx, landmarks[9].y - wy)
    sx = max(sx, 1e-6)
    vertical = abs(tx - wx) < 0.65 * sx
    thumb_up = bool(thumb_ext and (wy - ty) > 0.55 * sx and vertical)
    thumb_down = bool(thumb_ext and (ty - wy) > 0.55 * sx and vertical)

    pinch_dist = math.hypot(landmarks[4].x - landmarks[8].x, landmarks[4].y - landmarks[8].y)
    pinch_ratio = pinch_dist / sx
    info = HandInfo(
        landmarks=landmarks,
        world=world,
        mp_name=mp_name,
        mp_score=mp_score,
        fingers=fingers,
        four_count=int(sum(fingers.values())),
        thumb_ext=thumb_ext,
        thumb_up=thumb_up,
        thumb_down=thumb_down,
        scale=scale,
        pinch_ratio=pinch_ratio,
    )
    info.kind = classify_hand(info)
    return info


def classify_hand(h: HandInfo) -> str:
    idx = h.fingers["index"]
    mid = h.fingers["middle"]
    rng = h.fingers["ring"]
    pnk = h.fingers["pinky"]

    # Basparmak + Isaret ucu birlesikse (Cimdik / Pinch) -> Pencere tutma hareketi
    if h.pinch_ratio < 0.28 and (mid or rng or h.four_count >= 1):
        return "PINCH"

    if h.four_count == 0:
        if h.thumb_up:
            return "THUMB_UP"
        if h.thumb_down:
            return "THUMB_DOWN"
        if h.mp_name == "Thumb_Up" and h.mp_score > 0.60:
            return "THUMB_UP"
        if h.mp_name == "Thumb_Down" and h.mp_score > 0.60:
            return "THUMB_DOWN"
        if h.mp_name == "Closed_Fist" or (not h.thumb_up and not h.thumb_down):
            return "FIST"
        return "NONE"

    # Shaka (Basparmak + Serce parmak acik, ortadaki 3 parmak kapali) -> Masaustunu goster
    if h.thumb_ext and pnk and not idx and not mid and not rng:
        return "SHAKA"

    # 4 Parmak acik, basparmak avuc icine dogru katliysa -> Gorev Gorunumu (Win+Tab)
    lm = h.landmarks
    thumb_tucked = math.hypot(lm[4].x - lm[17].x, lm[4].y - lm[17].y) < math.hypot(lm[2].x - lm[17].x, lm[2].y - lm[17].y) * 1.25
    if h.four_count == 4 and (not h.thumb_ext or thumb_tucked):
        return "FOUR"

    if h.four_count >= 4 and h.thumb_ext and not thumb_tucked:
        return "OPEN"
    if idx and not mid and not rng and not pnk:
        return "ONE"
    if idx and mid and not rng and not pnk:
        return "TWO"
    if idx and mid and rng and not pnk:
        return "THREE"
    return "NONE" 

class GestureStabilizer:
    """Majority vote over recent frames to remove classification flicker."""

    def __init__(self, window: int = 6, need: int = 4):
        self.hist: deque[str] = deque(maxlen=window)
        self.need = need
        self.last: str | None = None

    def push(self, kind: str) -> str | None:
        self.hist.append(kind)
        counts: dict[str, int] = {}
        for k in self.hist:
            counts[k] = counts.get(k, 0) + 1
        best = max(counts, key=counts.get)
        if counts[best] >= self.need:
            self.last = best
        return self.last

    def reset(self) -> None:
        self.hist.clear()
        self.last = None


@dataclass
class HoldState:
    key: str | None = None
    started: float = 0.0
    fired: bool = False

    def update(self, key: str, now: float, duration: float) -> float:
        if self.key != key:
            self.key = key
            self.started = now
            self.fired = False
        return min(1.0, (now - self.started) / max(duration, 1e-6))

    def ready(self, now: float, duration: float) -> bool:
        return (not self.fired) and (self.key is not None) and (now - self.started) >= duration

    def reset(self) -> None:
        self.key = None
        self.fired = False


class GestureEngine:
    def __init__(self):
        self.recognizer = None

    def ensure(self) -> bool:
        if self.recognizer is not None:
            return True
        if not os.path.exists(GESTURE_MODEL_PATH):
            log.warning("Jest modeli bulunamadi: %s", GESTURE_MODEL_PATH)
            return False
        try:
            opts = mp.tasks.vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_buffer=read_file_bytes(GESTURE_MODEL_PATH)
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.72,
                min_hand_presence_confidence=0.72,
                min_tracking_confidence=0.68,
            )
            self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(opts)
            log.info("Jest motoru hazir (MediaPipe Gesture Recognizer).")
            return True
        except Exception:
            log.exception("Jest modeli yuklenemedi")
            return False

    def process(self, frame) -> list[HandInfo]:
        if self.recognizer is None:
            return []
        try:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = self.recognizer.recognize(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
        except Exception:
            log.debug("Jest kare hatasi", exc_info=True)
            return []
        hands: list[HandInfo] = []
        gestures = res.gestures or []
        worlds = res.hand_world_landmarks or []
        for i, lm in enumerate(res.hand_landmarks or []):
            world = worlds[i] if i < len(worlds) else None
            name = ""
            score = 0.0
            if i < len(gestures) and gestures[i]:
                top = gestures[i][0]
                name = top.category_name or ""
                score = float(top.score)
            hinfo = analyze_hand(lm, world, name, score)
            # Cok kucuk veya bozuk oranli arka plan nesnelerini ele
            px_scale = math.hypot((lm[9].x - lm[0].x) * frame.shape[1], (lm[9].y - lm[0].y) * frame.shape[0])
            if px_scale >= 58.0 and (score >= 0.55 or hinfo.four_count >= 1 or hinfo.thumb_ext):
                hands.append(hinfo)
        return hands

    def close(self) -> None:
        if self.recognizer is not None:
            try:
                self.recognizer.close()
            except Exception:
                pass


class MultiAngleEnroller:
    """Face-ID style 5-pose guided enrollment with 40 embeddings."""

    STAGES = [
        ("1/5  Kameraya DUZ bakin", "front", ""),
        ("2/5  Basinizi hafif SOLA cevirin", "left", "sola"),
        ("3/5  Basinizi hafif SAGA cevirin", "right", "saga"),
        ("4/5  Basinizi hafif YUKARI kaldirin", "up", "yukari"),
        ("5/5  Basinizi hafif ASAGI egdirin", "down", "asagi"),
    ]
    SAMPLES_PER_STAGE = 8
    STAGE_GRACE = 2.2

    def __init__(self):
        self.stage_idx = 0
        self.stage_started_at = time.monotonic()
        self.last_capture_at = 0.0
        self.samples: list[np.ndarray] = []
        self.geom_samples: list[np.ndarray] = []
        self.all: list[np.ndarray] = []
        self.all_geom: list[np.ndarray] = []
        self.last_feature: np.ndarray | None = None

    @property
    def is_done(self) -> bool:
        return self.stage_idx >= len(self.STAGES)

    @property
    def total_target(self) -> int:
        return len(self.STAGES) * self.SAMPLES_PER_STAGE

    def _pose_ok(self, key: str, yaw: float, pitch: float) -> bool:
        if key == "front":
            return abs(yaw) < 0.22
        if key == "left":
            return yaw < -0.18
        if key == "right":
            return yaw > 0.18
        if key == "up":
            return pitch < 0.40
        if key == "down":
            return pitch > 0.56
        return True

    def _quality_ok(self, frame, fd: FaceDetection) -> bool:
        x, y, w, h = fd.box
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if x2 - x1 < 40 or y2 - y1 < 40:
            return False
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return True

    def process(self, frame, faces: list[FaceDetection], recognizer, now: float) -> "EnrollFrame":
        total_done = len(self.all) + len(self.samples)
        total = self.total_target
        prompt, key, hint = self.STAGES[min(self.stage_idx, len(self.STAGES) - 1)]
        note = "Kameraya bakin"
        note_color = COL_MUTED
        face_hud: HudFace | None = None

        if self.is_done:
            return EnrollFrame(self._info(prompt, note, note_color, total_done), None, True)

        best = max(faces, key=lambda f: f.area) if faces else None
        if best is None:
            note = "Yuz algilanamadi - kameraya bakin"
            note_color = COL_AMBER
        else:
            face_hud = HudFace(best.box, "KAYIT", COL_ACCENT)
            yaw = pitch = 0.0
            if best.row is not None:
                try:
                    yaw, pitch = head_pose(best.row)
                except Exception:
                    pass
            partial = face_is_partial(best, frame.shape[1], frame.shape[0])
            pose_ok = self._pose_ok(key, yaw, pitch)
            if not pose_ok and (now - self.stage_started_at) > self.STAGE_GRACE:
                pose_ok = True
            quality_ok = self._quality_ok(frame, best)

            if partial:
                note = "Yuzu cerceveye ortalayin"
                note_color = COL_AMBER
                face_hud = HudFace(best.box, "ORTALAYIN", COL_AMBER)
            elif not quality_ok:
                note = "Goruntu net degil - isiga donun"
                note_color = COL_AMBER
            elif not pose_ok:
                note = f"Basinizi {hint} cevirin"
                note_color = COL_ACCENT
            elif (now - self.last_capture_at) >= 0.10:
                dup = False
                if self.last_feature is not None:
                    try:
                        dup = float(recognizer.match(
                            recognizer.feature(recognizer.alignCrop(frame, best.row)),
                            self.last_feature,
                            cv2.FaceRecognizerSF_FR_COSINE,
                        )) > 0.998
                    except cv2.error:
                        dup = False
                if not dup:
                    try:
                        aligned = recognizer.alignCrop(frame, best.row)
                        feat = np.asarray(recognizer.feature(aligned), dtype=np.float32)
                        self.samples.append(feat)
                        gvec = extract_eye_face_geometry(best.landmarks)
                        if gvec is not None:
                            self.geom_samples.append(gvec)
                        self.last_feature = feat
                        self.last_capture_at = now
                        note = "Göz ve yüz noktaları kaydediliyor..."
                        note_color = COL_GREEN
                        mp_pts, eye_pts, w_lines, iris_pts = fd_hud_points(best, frame.shape[1], frame.shape[0])
                        face_hud = HudFace(best.box, "KAYDEDİLİYOR", COL_GREEN, mp_pts, eye_pts, w_lines, iris_pts)
                    except cv2.error:
                        note = "Yuzu ortalayin"
                        note_color = COL_AMBER

            if len(self.samples) >= self.SAMPLES_PER_STAGE:
                self.all.extend(self.samples)
                self.all_geom.extend(self.geom_samples)
                self.samples.clear()
                self.geom_samples.clear()
                self.last_feature = None
                self.stage_idx += 1
                self.stage_started_at = now

        info = self._info(prompt, note, note_color, len(self.all) + len(self.samples))
        return EnrollFrame(info, face_hud, self.is_done)

    def _info(self, prompt: str, note: str, note_color, total_done: int) -> "HudEnroll":
        return HudEnroll(
            prompt=prompt,
            note=note,
            note_color=note_color,
            stage_idx=min(self.stage_idx, len(self.STAGES) - 1),
            total_stages=len(self.STAGES),
            progress=min(1.0, total_done / float(self.total_target)),
            samples_done=total_done,
            total_target=self.total_target,
        )

    def save(self) -> bool:
        if len(self.all) < 10:
            return False
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            arr = np.array(self.all, dtype=np.float32)
            if self.all_geom:
                garr = np.array(self.all_geom, dtype=np.float32)
                np.savez_compressed(OWNER_MODEL_PATH, embeddings=arr, geom_embeddings=garr)
            else:
                np.savez_compressed(OWNER_MODEL_PATH, embeddings=arr)
            log.info("Yuz profili kaydedildi (%d ornek).", len(arr))
            return True
        except Exception:
            log.exception("Yuz profili kaydedilemedi")
            return False


@dataclass
class EnrollFrame:
    info: "HudEnroll"
    face: "HudFace | None"
    done: bool


@dataclass
class HudFace:
    box: tuple[int, int, int, int]
    label: str
    color: tuple[int, int, int]
    points: list[tuple[int, int]] | None = None
    eye_points: list[tuple[int, int]] | None = None
    mesh_lines: list[tuple[tuple[int, int], tuple[int, int]]] | None = None
    iris_points: list[tuple[int, int]] | None = None


@dataclass
class HudHand:
    label: str
    hint: str
    color: tuple[int, int, int]
    fingers: list[bool]
    progress: float


@dataclass
class HudEnroll:
    prompt: str
    note: str
    note_color: tuple[int, int, int]
    stage_idx: int
    total_stages: int
    progress: float
    samples_done: int
    total_target: int


@dataclass
class HudScene:
    status: str
    status_color: tuple[int, int, int]
    detail: str
    fps: float
    faces: list[HudFace] = field(default_factory=list)
    hand: HudHand | None = None
    enrolled: HudEnroll | None = None
    paused: bool = False
    scan_phase: float = 0.0
    toast: tuple[str, tuple[int, int, int]] | None = None
    shockwaves: list[tuple[int, int, float, tuple[int, int, int]]] = field(default_factory=list)


_FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (
        ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "calibri.ttf")
    )
    for name in names:
        path = os.path.join(_FONT_DIR, name)
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


class HudRenderer:
    def __init__(self):
        self._fonts: dict[tuple[bool, int], ImageFont.ImageFont] = {}

    def _f(self, bold: bool, size: float):
        key = (bold, max(6, int(round(size))))
        font = self._fonts.get(key)
        if font is None:
            font = _load_font(bold, key[1])
            self._fonts[key] = font
        return font

    @staticmethod
    def _fit(font, text: str, max_width: float) -> str:
        if font.getlength(text) <= max_width:
            return text
        while text and font.getlength(text + "…") > max_width:
            text = text[:-1]
        return text + "…"

    def _panel(self, img, x, y, w, h, radius=14, fill=COL_PANEL, edge=COL_PANEL_EDGE):
        w = max(2, min(int(w), img.width))
        h = max(2, min(int(h), img.height))
        x = max(0, min(int(x), img.width - w))
        y = max(0, min(int(y), img.height - h))
        radius = max(2, min(int(radius), w // 2, h // 2))
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=fill, outline=edge, width=1)
        img.alpha_composite(layer, (x, y))
        return x, y, w, h

    def render(self, frame_bgr: np.ndarray, scene: HudScene) -> np.ndarray:
        try:
            return self._render(frame_bgr, scene)
        except Exception:
            log.exception("HUD render hatasi; ham kare kullaniliyor.")
            return frame_bgr

    def _render(self, frame_bgr: np.ndarray, scene: HudScene) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        s = max(0.55, min(1.6, w / 1280.0))
        px = lambda v: max(1, int(round(v * s)))
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")

        self._hud_reticle_overlay(img, px, s, scene)
        if scene.enrolled is None:
            self._app_card(img, px, s)
            self._status_card(img, px, s, scene)
            self._legend(img, px, s)
        self._faces(img, px, s, scene)
        if scene.shockwaves:
            self._shockwaves(img, px, scene.shockwaves)
        if scene.hand is not None and scene.enrolled is None:
            self._hand_card(img, px, s, scene)
        if scene.enrolled is not None:
            self._enroll_card(img, px, s, scene.enrolled)
        if scene.toast is not None:
            self._toast(img, px, s, scene.toast)
        if scene.paused:
            self._paused(img, px, s)

        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGBA2BGR)

    def _app_card(self, img, px, s):
        d = ImageDraw.Draw(img)
        pad = px(14)
        f_title = self._f(True, px(18))
        f_sub = self._f(False, px(9.5))
        title = "DESKGUARD"
        accent = " AI"
        sub = "Face ID · Jest Kontrol · Oto Kilit"
        w = pad * 2 + px(34) + px(10) + int(f_title.getlength(title + accent))
        w = min(max(w, pad * 2 + px(180)), img.width - px(32))
        h = px(58)
        x, y, w, h = self._panel(img, px(16), px(14), w, h, px(16))
        cx, cy, r = x + pad + px(15), y + h // 2, px(15)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(*COL_ACCENT, 255), width=px(1.6))
        shield = [
            (cx, cy - r * 0.62),
            (cx + r * 0.55, cy - r * 0.32),
            (cx + r * 0.55, cy + r * 0.18),
            (cx, cy + r * 0.66),
            (cx - r * 0.55, cy + r * 0.18),
            (cx - r * 0.55, cy - r * 0.32),
        ]
        d.polygon(shield, fill=(*COL_ACCENT, 255))
        d.line(
            [(cx - r * 0.24, cy + r * 0.02), (cx - r * 0.06, cy + r * 0.20), (cx + r * 0.28, cy - r * 0.16)],
            fill=(*COL_DARK, 255),
            width=px(2),
            joint="curve",
        )
        tx = cx + r + px(10)
        d.text((tx, y + pad + px(1)), title, font=f_title, fill=(*COL_WHITE, 255), anchor="la")
        ax = tx + f_title.getlength(title)
        d.text((ax, y + pad + px(1)), accent, font=f_title, fill=(*COL_ACCENT, 255), anchor="la")
        d.text(
            (tx, y + pad + px(26)),
            self._fit(f_sub, sub, w - (tx - x) - pad),
            font=f_sub,
            fill=(*COL_MUTED, 255),
            anchor="la",
        )

    def _status_card(self, img, px, s, scene: HudScene):
        d = ImageDraw.Draw(img)
        pad = px(14)
        f_main = self._f(True, px(15.5))
        f_detail = self._f(False, px(9.5))
        main = scene.status
        detail = scene.detail
        dot = px(5)
        detail_w = int(f_detail.getlength(detail))
        main_w = int(f_main.getlength(main))
        w = pad * 2 + dot * 2 + px(8) + max(main_w, detail_w)
        w = min(w, img.width - px(32))
        h = px(56)
        x = img.width - px(16) - w
        x, y, w, h = self._panel(img, x, px(14), w, h, px(16))
        dcx, dcy = x + pad + dot, y + px(18)
        d.ellipse((dcx - dot, dcy - dot, dcx + dot, dcy + dot), fill=(*scene.status_color, 255))
        tx = dcx + dot + px(8)
        d.text(
            (tx, dcy),
            self._fit(f_main, main, w - (tx - x) - pad),
            font=f_main,
            fill=(*COL_WHITE, 255),
            anchor="lm",
        )
        d.text(
            (x + pad, y + h - px(13)),
            self._fit(f_detail, detail, w - pad * 2),
            font=f_detail,
            fill=(*COL_MUTED, 255),
            anchor="lm",
        )

    def _hud_reticle_overlay(self, img, px, s, scene: HudScene):
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        w, h = img.size
        m = px(10)
        tick = px(22)
        c_line = (*COL_ACCENT, 70)
        # Dis vizor kose cizgileri
        d.line([(m, m + tick), (m, m), (m + tick, m)], fill=c_line, width=px(2))
        d.line([(w - m - tick, m), (w - m, m), (w - m, m + tick)], fill=c_line, width=px(2))
        d.line([(m, h - m - tick), (m, h - m), (m + tick, h - m)], fill=c_line, width=px(2))
        d.line([(w - m - tick, h - m), (w - m, h - m), (w - m, h - m - tick)], fill=c_line, width=px(2))
        # Sag ve sol kenar hareketli tarama cetveli
        scan_y = int((0.5 + 0.44 * math.sin(scene.scan_phase * 0.45)) * h)
        d.line([(m, scan_y), (m + px(14), scan_y)], fill=(*COL_ACCENT, 150), width=px(2))
        d.line([(w - m - px(14), scan_y), (w - m, scan_y)], fill=(*COL_ACCENT, 150), width=px(2))
        img.alpha_composite(overlay)

    def _shockwaves(self, img, px, waves):
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        for cx, cy, prog, col in waves:
            r1 = int(px(28) + prog * px(260))
            r2 = int(px(12) + prog * px(170))
            alpha1 = max(0, int(220 * (1.0 - prog)))
            alpha2 = max(0, int(150 * (1.0 - prog)))
            if alpha1 > 4:
                d.ellipse((cx - r1, cy - r1, cx + r1, cy + r1), outline=(*col, alpha1), width=px(3))
            if alpha2 > 4:
                d.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(*COL_WHITE, alpha2), width=px(2))
        img.alpha_composite(overlay)

    def _faces(self, img, px, s, scene: HudScene):
        # Yari saydam katmanda 3D biyometrik wireframe ag ve taktiksel kose braketleri
        holo = Image.new("RGBA", img.size, (0, 0, 0, 0))
        hd = ImageDraw.Draw(holo)
        for face in scene.faces:
            x, y, w, h = face.box
            x = max(0, min(x, img.width - 2))
            y = max(0, min(y, img.height - 2))
            x2 = max(x + 2, min(x + w, img.width - 1))
            y2 = max(y + 2, min(y + h, img.height - 1))
            color = (*face.color, 255)
            wire_col = (*face.color, 95)

            if face.mesh_lines:
                for p1, p2 in face.mesh_lines:
                    hd.line([p1, p2], fill=wire_col, width=1)

            # Taktiksel kose nisangahlari (Iron Man HUD kask tarzi)
            blen = max(px(14), int(min(x2 - x, y2 - y) * 0.22))
            bw = px(3)
            hd.line([(x, y + blen), (x, y), (x + blen, y)], fill=color, width=bw)
            hd.line([(x2 - blen, y), (x2, y), (x2, y + blen)], fill=color, width=bw)
            hd.line([(x, y2 - blen), (x, y2), (x + blen, y2)], fill=color, width=bw)
            hd.line([(x2 - blen, y2), (x2, y2), (x2, y2 - blen)], fill=color, width=bw)

            # Dönen dış biyometrik halka yayı
            cx, cy = (x + x2) // 2, (y + y2) // 2
            rr = int(max(x2 - x, y2 - y) * 0.56)
            deg = int((scene.scan_phase * 28) % 360)
            hd.arc((cx - rr, cy - rr, cx + rr, cy + rr), start=deg, end=deg + 65, fill=(*face.color, 130), width=px(2))
            hd.arc((cx - rr, cy - rr, cx + rr, cy + rr), start=deg + 180, end=deg + 245, fill=(*face.color, 130), width=px(2))

            # Biyometrik lazer tarama cizgisi + parlama
            sy = int(y + (0.5 + 0.5 * math.sin(scene.scan_phase)) * max(1, y2 - y))
            sy = max(y + 2, min(sy, y2 - 2))
            hd.line([(x + px(4), sy), (x2 - px(4), sy)], fill=color, width=px(2))
            hd.line([(x + px(8), sy - px(3)), (x2 - px(8), sy - px(3))], fill=(*face.color, 90), width=1)
            hd.line([(x + px(8), sy + px(3)), (x2 - px(8), sy + px(3))], fill=(*face.color, 90), width=1)

            if face.points:
                pr = max(1, px(1.6))
                for (mx, my) in face.points:
                    hd.ellipse((mx - pr, my - pr, mx + pr, my + pr), fill=(*COL_ACCENT, 210))
            if face.eye_points:
                er = max(2, px(2.1))
                for (ex, ey) in face.eye_points:
                    hd.ellipse((ex - er, ey - er, ex + er, ey + er), fill=color)
            if face.iris_points:
                ir = max(4, px(5.5))
                for (ix, iy) in face.iris_points:
                    hd.ellipse((ix - ir, iy - ir, ix + ir, iy + ir), outline=(*COL_WHITE, 230), width=1)
                    hd.ellipse((ix - 2, iy - 2, ix + 2, iy + 2), fill=(*COL_ACCENT, 255))

        img.alpha_composite(holo)
        d = ImageDraw.Draw(img)
        for face in scene.faces:
            x, y, w, h = face.box
            x = max(0, min(x, img.width - 2))
            y = max(0, min(y, img.height - 2))
            y2 = max(y + 2, min(y + h, img.height - 1))
            color = (*face.color, 255)
            f_chip = self._f(True, px(11))
            label = self._fit(f_chip, face.label, img.width - px(60))
            dot = px(3.5)
            chip_w = int(f_chip.getlength(label)) + px(26) + int(dot * 2)
            chip_h = px(24)
            chip_x = max(px(2), min(x, img.width - chip_w - 2))
            chip_y = y - chip_h - px(6)
            if chip_y < px(2):
                chip_y = min(y2 + px(6), img.height - chip_h - 2)
            d.rounded_rectangle(
                (chip_x, chip_y, chip_x + chip_w, chip_y + chip_h),
                radius=px(12),
                fill=(*COL_DARK, 235),
                outline=color,
                width=1,
            )
            dcx = chip_x + px(11) + dot
            dcy = chip_y + chip_h // 2
            d.ellipse((dcx - dot, dcy - dot, dcx + dot, dcy + dot), fill=color)
            d.text(
                (dcx + dot + px(6), dcy),
                label,
                font=f_chip,
                fill=(*COL_WHITE, 255),
                anchor="lm",
            )
    def _hand_card(self, img, px, s, scene: HudScene):
        d = ImageDraw.Draw(img)
        hand = scene.hand
        legend_h = px(46)
        card_w = px(300)
        card_h = px(132)
        x = px(16)
        y = img.height - px(16) - legend_h - px(12) - card_h
        pad = px(16)
        x, y, card_w, card_h = self._panel(img, x, y, card_w, card_h, px(16))
        f_cap = self._f(True, px(8.5))
        f_big = self._f(True, px(21))
        f_hint = self._f(False, px(10.5))
        f_dot = self._f(True, px(8))

        d.text((x + pad, y + px(12)), "JEST KONTROLÜ", font=f_cap, fill=(*COL_MUTED, 255), anchor="la")
        d.text(
            (x + pad, y + px(34)),
            self._fit(f_big, hand.label, card_w - pad * 2 - px(6)),
            font=f_big,
            fill=(*hand.color, 255),
            anchor="la",
        )
        d.text(
            (x + pad, y + px(62)),
            self._fit(f_hint, hand.hint, card_w - pad * 2 - px(6)),
            font=f_hint,
            fill=(*COL_MUTED, 255),
            anchor="la",
        )

        labels = ["B", "İ", "O", "Y", "S"]
        spacing = px(24)
        start_x = x + pad + px(7)
        cy = y + px(93)
        for i, (letter, on) in enumerate(zip(labels, hand.fingers)):
            cx = start_x + i * spacing
            r = px(8)
            if on:
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*hand.color, 255))
                d.text((cx, cy), letter, font=f_dot, fill=(*COL_DARK, 255), anchor="mm")
            else:
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(*COL_MUTED, 130), width=1)
                d.text((cx, cy), letter, font=f_dot, fill=(*COL_MUTED, 200), anchor="mm")

        bar_x = x + pad + px(140)
        bar_w = card_w - pad - px(140) - pad
        bar_y = cy - px(4)
        d.rounded_rectangle(
            (bar_x, bar_y, bar_x + bar_w, bar_y + px(8)),
            radius=px(4),
            fill=(*COL_DARK, 220),
            outline=(*COL_PANEL_EDGE[:3], 255),
            width=1,
        )
        if hand.progress > 0:
            fill_w = max(px(8), int(bar_w * min(1.0, hand.progress)))
            d.rounded_rectangle(
                (bar_x, bar_y, bar_x + fill_w, bar_y + px(8)),
                radius=px(4),
                fill=(*hand.color, 255),
            )

    def _legend(self, img, px, s):
        d = ImageDraw.Draw(img)
        items = [
            (COL_SKY, "1/2/3 Parmak → Masaüstü"),
            (COL_GREEN, "Başparmak ↑↓ → Kaydır"),
            (COL_ACCENT, "Açık El → Oynat/Duraklat"),
            (COL_AMBER, "Çimdik → Pencere Taşı · Savur → Yasla/Tam Ekran"),
            (COL_RED, "Alkış → Kilitle"),
        ]
        pad = px(16)
        sep = px(14)
        dot_r = px(3)
        h = px(46)
        max_w = img.width - px(32)

        for size, drop in ((10.5, 0), (9.0, 1), (8.0, 2)):
            font = self._f(False, px(size))
            chosen = items[: len(items) - drop] if drop else items
            widths = [int(font.getlength(t)) + dot_r * 2 + px(7) for _, t in chosen]
            total = sum(widths) + sep * (len(chosen) - 1) + pad * 2
            if total <= max_w or size <= 8.0:
                break
        total = min(total, max_w)
        x = (img.width - total) // 2
        y = img.height - px(16) - h
        x, y, total, h = self._panel(img, x, y, total, h, px(14))
        cx = x + pad
        cy = y + h // 2
        for (color, text), w_item in zip(chosen, widths):
            d.ellipse((cx, cy - dot_r, cx + dot_r * 2, cy + dot_r), fill=(*color, 255))
            d.text(
                (cx + dot_r * 2 + px(7), cy),
                text,
                font=font,
                fill=(*COL_MUTED, 255),
                anchor="lm",
            )
            cx += w_item + sep
            if cx < x + total - pad:
                d.text((cx - sep - px(4), cy), "·", font=font, fill=(*COL_MUTED, 120), anchor="mm")

    def _enroll_card(self, img, px, s, info: HudEnroll):
        d = ImageDraw.Draw(img)
        pad = px(18)
        card_w = min(img.width - px(32), px(620))
        card_h = px(118)
        x = (img.width - card_w) // 2
        y = px(14)
        x, y, card_w, card_h = self._panel(img, x, y, card_w, card_h, px(16))
        f_cap = self._f(True, px(10.5))
        f_prompt = self._f(True, px(18))
        f_note = self._f(False, px(10.5))
        f_small = self._f(False, px(8.5))

        d.text((x + pad, y + px(13)), "FACE ID KAYDI", font=f_cap, fill=(*COL_ACCENT, 255), anchor="la")
        stage_text = f"ADIM {info.stage_idx + 1}/{info.total_stages}"
        d.text(
            (x + card_w - pad, y + px(13)),
            stage_text,
            font=f_cap,
            fill=(*COL_MUTED, 255),
            anchor="ra",
        )
        d.text(
            (x + pad, y + px(36)),
            self._fit(f_prompt, info.prompt, card_w - pad * 2),
            font=f_prompt,
            fill=(*COL_WHITE, 255),
            anchor="la",
        )
        d.text(
            (x + pad, y + px(64)),
            self._fit(f_note, info.note, card_w - pad * 2 - px(90)),
            font=f_note,
            fill=(*info.note_color, 255),
            anchor="la",
        )
        d.text(
            (x + card_w - pad, y + px(64)),
            f"{info.samples_done}/{info.total_target}",
            font=f_small,
            fill=(*COL_MUTED, 255),
            anchor="ra",
        )
        bar_y = y + card_h - px(20)
        bar_w = card_w - pad * 2
        d.rounded_rectangle(
            (x + pad, bar_y, x + pad + bar_w, bar_y + px(8)),
            radius=px(4),
            fill=(*COL_DARK, 220),
            outline=(*COL_PANEL_EDGE[:3], 255),
            width=1,
        )
        fill_w = max(px(8), int(bar_w * min(1.0, info.progress)))
        d.rounded_rectangle(
            (x + pad, bar_y, x + pad + fill_w, bar_y + px(8)),
            radius=px(4),
            fill=(*COL_GREEN, 255),
        )

    def _toast(self, img, px, s, toast):
        title, color = toast
        d = ImageDraw.Draw(img)
        f = self._f(True, px(15))
        w = int(f.getlength(title)) + px(56)
        h = px(48)
        x = (img.width - w) // 2
        y = px(150)
        x, y, w, h = self._panel(img, x, y, w, h, px(14), fill=(8, 14, 26, 220))
        d.ellipse((x + px(18), y + h // 2 - px(4), x + px(26), y + h // 2 + px(4)), fill=(*color, 255))
        d.text((x + px(34), y + h // 2), title, font=f, fill=(*COL_WHITE, 255), anchor="lm")

    def _paused(self, img, px, s):
        dim = Image.new("RGBA", img.size, (4, 6, 12, 105))
        img.alpha_composite(dim)
        d = ImageDraw.Draw(img)
        w = min(img.width - px(32), px(420))
        h = px(96)
        x = (img.width - w) // 2
        y = (img.height - h) // 2
        x, y, w, h = self._panel(img, x, y, w, h, px(18), fill=(8, 14, 26, 235))
        f1 = self._f(True, px(21))
        f2 = self._f(False, px(10))
        d.text((x + w // 2, y + px(34)), "DURAKLATILDI", font=f1, fill=(*COL_AMBER, 255), anchor="mm")
        d.text(
            (x + w // 2, y + px(66)),
            "Devam etmek için tepsi menüsü: Devam Et",
            font=f2,
            fill=(*COL_MUTED, 255),
            anchor="mm",
        )


def draw_hand_skeleton(
    frame,
    landmarks,
    color_rgb: tuple[int, int, int],
    phase: float = 0.0,
    trail_pts: list[tuple[int, int]] | None = None,
    pinch_ratio: float = 1.0,
    hold_progress: float = 0.0,
) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    color = (color_rgb[2], color_rgb[1], color_rgb[0])
    cyan = (255, 220, 60)

    # 1. El hareket ettikce arkada neon plazma kuyrugu (Motion Trail)
    if trail_pts and len(trail_pts) >= 2:
        n_tr = len(trail_pts)
        for idx in range(1, n_tr):
            ratio = idx / float(n_tr)
            thick = max(1, int(ratio * 7))
            c_tr = (int(cyan[0] * ratio), int(cyan[1] * ratio), int(cyan[2] * ratio))
            cv2.line(frame, trail_pts[idx - 1], trail_pts[idx], c_tr, thick, cv2.LINE_AA)

    # 2. Cift katmanli neon iskelet hatlari
    for a, b in HAND_EDGES:
        cv2.line(frame, pts[a], pts[b], (6, 10, 18), 6, cv2.LINE_AA)
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

    # 3. Avuc ici cok halkali donen Arc-Reaktor + sarj halkasi
    cx, cy = pts[9]
    cv2.circle(frame, (cx, cy), 26, color, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 17, cyan, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1, cv2.LINE_AA)
    rot = int((phase * 45) % 360)
    cv2.ellipse(frame, (cx, cy), (22, 22), 0, rot, rot + 80, cyan, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy), (22, 22), 0, rot + 180, rot + 260, cyan, 2, cv2.LINE_AA)
    if hold_progress > 0.02:
        sweep = int(360 * min(1.0, hold_progress))
        cv2.ellipse(frame, (cx, cy), (31, 31), -90, 0, sweep, (80, 255, 140), 3, cv2.LINE_AA)
    for ang_deg in (0, 90, 180, 270):
        rad = math.radians(ang_deg + rot * 0.5)
        x1, y1 = int(cx + math.cos(rad) * 14), int(cy + math.sin(rad) * 14)
        x2, y2 = int(cx + math.cos(rad) * 28), int(cy + math.sin(rad) * 28)
        cv2.line(frame, (x1, y1), (x2, y2), cyan, 1, cv2.LINE_AA)

    # 4. Basparmak - Isaret parmagi arasinda cimdik plazma ark / kivilcim efekti
    p4, p8 = pts[4], pts[8]
    if pinch_ratio < 0.48:
        mx, my = (p4[0] + p8[0]) // 2, (p4[1] + p8[1]) // 2
        jx = mx + int(math.sin(phase * 7.0) * 6)
        jy = my + int(math.cos(phase * 9.0) * 6)
        cv2.line(frame, p4, (jx, jy), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (jx, jy), p8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (mx, my), 10, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (mx, my), 4, (255, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.line(frame, p4, p8, cyan, 1, cv2.LINE_AA)

    # 5. Parmak ucu enerji dugumleri
    for i, pt in enumerate(pts):
        if i in (4, 8, 12, 16, 20):
            pulse_r = 8 + int(2.5 * math.sin(phase * 3.0 + i))
            cv2.circle(frame, pt, pulse_r, color, 1, cv2.LINE_AA)
            cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, 3, color, -1, cv2.LINE_AA)

def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
        except cv2.error:
            pass
        ok, _ = cap.read()
        if ok:
            log.info("Kamera acildi: index=%s backend=%s (%dx%d)", index, backend, width, height)
            return cap
        cap.release()
    return cv2.VideoCapture()


def detect_motion(prev_gray, curr_gray, threshold_area: int = 350) -> bool:
    if prev_gray is None:
        return False
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return any(cv2.contourArea(c) >= threshold_area for c in contours)


def safe_close_window(win_name: str) -> None:
    try:
        cv2.destroyWindow(win_name)
        for _ in range(5):
            cv2.waitKey(1)
    except cv2.error:
        pass


def _fmt_duration(seconds: float) -> str:
    sec = int(max(0, seconds))
    h, m, ss = sec // 3600, (sec % 3600) // 60, sec % 60
    if h:
        return f"{h}sa {m:02d}dk"
    if m:
        return f"{m}dk {ss:02d}sn"
    return f"{ss}sn"


def _fmt_clock(seconds: float) -> str:
    sec = int(max(0, seconds))
    h, m, ss = sec // 3600, (sec % 3600) // 60, sec % 60
    if h:
        return f"{h}:{m:02d}:{ss:02d}"
    return f"{m:02d}:{ss:02d}"


def create_tray_image(rgb: tuple[int, int, int]) -> Image.Image:
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = cy = size // 2
    r = 30
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(10, 16, 30, 255), outline=(80, 110, 140, 120), width=2)
    shield = [
        (cx, cy - 16),
        (cx + 11, cy - 9),
        (cx + 11, cy + 5),
        (cx, cy + 18),
        (cx - 11, cy + 5),
        (cx - 11, cy - 9),
    ]
    d.polygon(shield, fill=(*rgb, 255))
    d.line([(cx - 5, cy + 1), (cx - 1, cy + 6), (cx + 6, cy - 4)], fill=(10, 16, 30, 255), width=3, joint="curve")
    return img


def set_tray(icon, rgb) -> None:
    try:
        icon.icon = create_tray_image(rgb)
    except Exception:
        pass


class AppState:
    def __init__(self, mode: str, timeout: float, face_auth: bool, sim_threshold: float):
        self.mode = mode
        self.timeout = timeout
        self.face_auth = face_auth
        self.gestures_enabled = True
        self.sim_threshold = sim_threshold
        self.enroll_requested = False
        self.paused = False
        self.preview_visible = False
        self.running = True
        self.away_count = 0
        self.active_seconds = 0.0
        self.stats_date = time.strftime("%Y-%m-%d")
        self.toast_text = ""
        self.toast_color = COL_GREEN
        self.toast_until = 0.0

    def toast(self, text: str, color=COL_GREEN, seconds: float = 2.0) -> None:
        self.toast_text = text
        self.toast_color = color
        self.toast_until = time.monotonic() + seconds


def _execute_action(action: str) -> None:
    if action == "lock":
        lock_windows()
    elif action == "play_pause":
        toggle_media_play_pause()
    elif action == "desktop_1":
        switch_to_desktop(1)
    elif action == "desktop_2":
        switch_to_desktop(2)
    elif action == "desktop_3":
        switch_to_desktop(3)
    elif action == "task_view":
        _combo([VK_LWIN, VK_TAB])
    elif action == "show_desktop":
        _combo([VK_LWIN, VK_D])
    elif action == "snap_left":
        _combo([VK_LWIN, VK_LEFT])
    elif action == "snap_right":
        _combo([VK_LWIN, VK_RIGHT])
    elif action == "win_max":
        _combo([VK_LWIN, VK_UP])
    elif action == "win_min":
        _combo([VK_LWIN, VK_DOWN])


_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
try:
    _dwmapi = ctypes.WinDLL("dwmapi")
except Exception:
    _dwmapi = None


def _is_taskbar_app(hwnd: int) -> str | None:
    if not _user32.IsWindowVisible(hwnd):
        return None
    if _user32.GetWindow(hwnd, 4) != 0:  # GW_OWNER == 4
        return None
    ex_style = _user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_APPWINDOW = 0x00040000
    if (ex_style & WS_EX_TOOLWINDOW) and not (ex_style & WS_EX_APPWINDOW):
        return None
    if _dwmapi is not None:
        cloaked = ctypes.c_int(0)
        if _dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0:
            if cloaked.value != 0:
                return None
    length = _user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return None
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.strip()
    if not title or title == "Program Manager" or "DeskGuard AI" in title:
        return None
    return title


def get_open_taskbar_windows(order_list: list[int]) -> list[tuple[int, str]]:
    found: dict[int, str] = {}
    z_order: list[int] = []

    def _cb(hwnd, _lparam):
        title = _is_taskbar_app(hwnd)
        if title is not None:
            h = int(hwnd)
            found[h] = title
            z_order.append(h)
        return True

    _user32.EnumWindows(_WNDENUMPROC(_cb), 0)
    if not order_list:
        order_list.extend(reversed(z_order))
    else:
        order_list[:] = [h for h in order_list if h in found]
        for h in reversed(z_order):
            if h not in order_list:
                order_list.append(h)
    return [(h, found[h]) for h in order_list if h in found]


def close_window_hwnd(hwnd: int) -> None:
    try:
        _user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
    except Exception:
        log.exception("Pencere kapatma hatasi")


def _make_preview_window(name: str, width: int, height: int) -> None:
    try:
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        sw = _user32.GetSystemMetrics(0)
        x = max(0, sw - width - 32)
        cv2.moveWindow(name, x, 40)
    except cv2.error:
        log.exception("Onizleme penceresi acilamadi")


def camera_loop(args, state: AppState, icon) -> None:
    try:
        cv2.startWindowThread()
    except cv2.error:
        pass

    face_engine = FaceEngine()
    face_engine.ensure()
    gesture_engine = GestureEngine()
    if state.gestures_enabled:
        state.gestures_enabled = gesture_engine.ensure()

    owner_embeddings = load_owner_embeddings()
    if state.face_auth and owner_embeddings is None:
        log.info("Yuz profili yok; Face ID kapali basliyor.")
        state.face_auth = False

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        log.error("Kamera (%s) acilamadi.", args.camera)
        show_message("DeskGuard AI", "Kamera açılamadı. Başka bir uygulama kamerayı kullanıyor olabilir.")
        state.running = False
        try:
            icon.stop()
        except Exception:
            pass
        return

    now = time.monotonic()
    last_seen_time = now
    last_owner_verified = now
    last_loop_time = now
    away_triggered = False
    away_triggered_at = 0.0
    stranger_frames = 0
    stranger_first_seen: float | None = None
    gaze_away_start: float | None = None
    video_paused_by_gaze = False
    prev_blur_gray = None
    scan_phase = 0.0
    frame_idx = 0
    fps_ema = 0.0
    last_frame_at = now
    read_fail_count = 0

    tracker = IdentityTracker(state.sim_threshold)
    stabilizer = GestureStabilizer()
    hold = HoldState()
    cooldowns: dict[str, float] = {}
    identity_cache: dict[int, tuple[str, str, tuple[int, int, int]]] = {}
    last_identity_eval = 0.0
    last_scroll_time = 0.0
    lock_cooldown_until = 0.0
    clap_dist: float | None = None
    hands_apart_at = 0.0
    last_clap_time = 0.0
    palm_trail: deque[tuple[float, float, float]] = deque(maxlen=12)
    active_shockwaves: list[tuple[float, int, int, tuple[int, int, int]]] = []
    last_swipe_time = 0.0
    was_pinching = False
    pinch_started_at = 0.0
    pinch_start_palm = (0.0, 0.0)
    last_quick_pinch_at = 0.0
    app_close_until = 0.0
    taskbar_order: list[int] = []
    open_hand_seen_at = 0.0
    dragging_window = False
    drag_anchor_hand: tuple[float, float] | None = None
    drag_anchor_cursor: tuple[int, int] | None = None
    drag_smooth_xy: tuple[float, float] | None = None
    drag_release_frames = 0

    live_enroller: MultiAngleEnroller | None = None
    enroll_window_open = False
    preview_open = False
    last_request_check = 0.0

    current_status = "BAŞLATILIYOR"
    current_status_color = COL_MUTED
    current_detail = ""
    current_faces: list[HudFace] = []
    current_hand: HudHand | None = None
    hud = HudRenderer()
    last_tray_rgb = (34, 197, 94)
    frame_time = 1.0 / max(5.0, float(args.fps))

    try:
        while state.running:
            loop_started = time.monotonic()
            today = time.strftime("%Y-%m-%d")
            if today != state.stats_date:
                state.stats_date = today
                state.away_count = 0
                state.active_seconds = 0.0

            if loop_started - last_request_check > 0.5:
                last_request_check = loop_started
                if os.path.exists(ENROLL_REQUEST_PATH):
                    try:
                        os.remove(ENROLL_REQUEST_PATH)
                    except OSError:
                        pass
                    state.enroll_requested = True

            ret, frame = cap.read()
            if not ret or frame is None:
                read_fail_count += 1
                time.sleep(0.03)
                if read_fail_count >= 90:
                    log.warning("Kamera akisi kesildi; yeniden deneniyor...")
                    cap.release()
                    cap = open_camera(args.camera, args.width, args.height)
                    read_fail_count = 0
                    if not cap.isOpened():
                        time.sleep(2.0)
                continue
            read_fail_count = 0
            frame = cv2.flip(frame, 1)
            now = loop_started
            frame_idx += 1
            scan_phase += 0.3
            dt = max(1e-3, now - last_frame_at)
            fps_ema = (1 - 0.1) * fps_ema + 0.1 * (1.0 / dt) if fps_ema else 1.0 / dt
            last_frame_at = now
            h_img, w_img = frame.shape[:2]

            if state.paused:
                last_seen_time = now
                last_loop_time = now
                if state.preview_visible:
                    if not preview_open:
                        _make_preview_window(PREVIEW_WINDOW, w_img, h_img)
                        preview_open = True
                    scene = HudScene(
                        status="DURAKLATILDI",
                        status_color=COL_AMBER,
                        detail="Sistem tepsisi > Devam Et",
                        fps=fps_ema,
                        paused=True,
                        scan_phase=scan_phase,
                    )
                    cv2.imshow(PREVIEW_WINDOW, hud.render(frame, scene))
                    key = cv2.waitKey(1) & 0xFF
                    self_closed = False
                    try:
                        self_closed = cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    except cv2.error:
                        self_closed = True
                    if self_closed or key in (ord("q"), 27):
                        state.preview_visible = False
                        preview_open = False
                        safe_close_window(PREVIEW_WINDOW)
                    elif key in (ord("p"), ord("P")):
                        state.paused = False
                        set_tray(icon, (34, 197, 94))
                else:
                    if preview_open:
                        safe_close_window(PREVIEW_WINDOW)
                        preview_open = False
                    cv2.waitKey(1)
                    time.sleep(0.15)
                continue

            faces = face_engine.detect(frame, use_fallback=(not face_engine.deep_ok))
            auth_active = state.face_auth and owner_embeddings is not None and face_engine.deep_ok

            if state.enroll_requested:
                if not face_engine.deep_ok:
                    face_engine._load_deep()
                if face_engine.detector is None or face_engine.recognizer is None:
                    log.warning("Kayit icin Face ID motoru gerekli; istek iptal edildi.")
                    state.enroll_requested = False
                    state.toast("Face ID motoru yok", COL_RED)
                    continue
                if preview_open:
                    safe_close_window(PREVIEW_WINDOW)
                    preview_open = False
                if live_enroller is None:
                    live_enroller = MultiAngleEnroller()
                if not enroll_window_open:
                    _make_preview_window(ENROLL_WINDOW, w_img, h_img)
                    enroll_window_open = True
                ef = live_enroller.process(frame, faces, face_engine.recognizer, now)
                scene = HudScene(
                    status="FACE ID KAYDI",
                    status_color=COL_ACCENT,
                    detail="Iptal: Q",
                    fps=fps_ema,
                    faces=[ef.face] if ef.face is not None else [],
                    enrolled=ef.info,
                    scan_phase=scan_phase,
                )
                cv2.imshow(ENROLL_WINDOW, hud.render(frame, scene))
                key = cv2.waitKey(1) & 0xFF
                try:
                    win_closed = cv2.getWindowProperty(ENROLL_WINDOW, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    win_closed = True
                last_seen_time = now
                last_loop_time = now

                if ef.done:
                    saved = live_enroller.save()
                    live_enroller = None
                    state.enroll_requested = False
                    safe_close_window(ENROLL_WINDOW)
                    enroll_window_open = False
                    if saved:
                        owner_embeddings = load_owner_embeddings()
                        state.face_auth = True
                        tracker.reset()
                        state.toast("YÜZ KAYDI TAMAMLANDI", COL_GREEN, 3.0)
                        log.info("Face ID kaydi tamamlandi.")
                    else:
                        state.toast("KAYIT BASARISIZ", COL_RED, 3.0)
                        log.warning("Face ID kaydi basarisiz.")
                elif win_closed or key in (ord("q"), 27):
                    log.info("Face ID kaydi iptal edildi.")
                    live_enroller = None
                    state.enroll_requested = False
                    safe_close_window(ENROLL_WINDOW)
                    enroll_window_open = False
                continue

            # ---------------- identity ----------------
            if faces and auth_active and (now - last_identity_eval) >= IDENTITY_EVAL_INTERVAL:
                last_identity_eval = now
                identity_cache = {}
                order = sorted(range(len(faces)), key=lambda i: faces[i].area, reverse=True)[:3]
                for rank, idx in enumerate(order):
                    fd = faces[idx]
                    raw, sim, raw_label = evaluate_face_identity(
                        frame, fd, face_engine.recognizer, owner_embeddings[0], state.sim_threshold, owner_embeddings[1]
                    )
                    if rank == 0:
                        tracked = tracker.update(raw, sim, now)
                        status = raw if raw in ("PARTIAL", "PROFILE") else tracked
                        if status == "OWNER":
                            ema = tracker.ema if tracker.ema is not None else sim
                            label = f"SAHİP %{max(0, min(100, int(round(ema * 100))))}"
                            color = COL_GREEN
                        elif status == "STRANGER":
                            label = f"YABANCI %{max(0, int(round(sim * 100)))}"
                            color = COL_RED
                        else:
                            label = raw_label
                            color = COL_AMBER
                    else:
                        status = raw
                        if status == "OWNER":
                            label = f"SAHİP %{max(0, min(100, int(round(sim * 100))))}"
                            color = COL_GREEN
                        elif status == "STRANGER":
                            label = f"YABANCI %{max(0, int(round(sim * 100)))}"
                            color = COL_RED
                        else:
                            label = raw_label
                            color = COL_AMBER
                    identity_cache[idx] = (status, label, color)
            elif not auth_active:
                identity_cache = {}

            face_hud_list: list[HudFace] = []
            owner_detected = False
            stranger_detected = False
            partial_detected = False
            looking_at_screen = False

            for i, fd in enumerate(faces):
                yaw = 0.0
                if fd.row is not None:
                    try:
                        yaw, _pitch = head_pose(fd.row)
                    except Exception:
                        yaw = 0.0
                if abs(yaw) < 0.42:
                    looking_at_screen = True

                if not auth_active:
                    owner_detected = True
                    mp_pts, eye_pts, w_lines, iris_pts = fd_hud_points(fd, w_img, h_img)
                    face_hud_list.append(HudFace(fd.box, "ALGILANDI", COL_GREEN, mp_pts, eye_pts, w_lines, iris_pts))
                    continue
                cached = identity_cache.get(i)
                if cached is not None:
                    status, label, color = cached
                else:
                    status, label, color = "UNCERTAIN", "ANALİZ…", COL_MUTED
                mp_pts, eye_pts, w_lines, iris_pts = fd_hud_points(fd, w_img, h_img)
                face_hud_list.append(HudFace(fd.box, label, color, mp_pts, eye_pts, w_lines, iris_pts))
                if status == "OWNER":
                    owner_detected = True
                elif status == "STRANGER":
                    stranger_detected = True
                elif status in ("PARTIAL", "PROFILE", "UNCERTAIN"):
                    partial_detected = True

            warmup = bool(faces) and auth_active and not identity_cache
            if auth_active:
                is_present = owner_detected
            else:
                is_present = bool(faces)

            fullscreen = is_fullscreen_active()

            if state.enroll_requested:
                continue

            stranger_should_lock = False
            if stranger_detected and not owner_detected and not partial_detected:
                is_present = False
                stranger_frames += 1
                if stranger_first_seen is None:
                    stranger_first_seen = now
                if (
                    stranger_frames >= STRANGER_FRAMES_TO_LOCK
                    and (now - stranger_first_seen) >= STRANGER_SECONDS_TO_LOCK
                    and not away_triggered
                ):
                    stranger_should_lock = True
            elif stranger_detected and not owner_detected:
                stranger_frames = max(0, stranger_frames - 1)
                is_present = (now - last_owner_verified) < RECENT_OWNER_WINDOW if auth_active else True
            else:
                if not owner_detected:
                    stranger_frames = 0
                    stranger_first_seen = None

            if warmup:
                is_present = True

            if not auth_active and faces:
                owner_detected = True

            if owner_detected:
                last_owner_verified = now
                stranger_frames = 0
                stranger_first_seen = None
                is_present = True

            elif stranger_should_lock:
                state.away_count += 1
                toggle_mute()
                toggle_media_play_pause()
                lock_windows()
                away_triggered = True
                away_triggered_at = now
                lock_cooldown_until = now + 2.5
                if last_tray_rgb != (239, 68, 68):
                    set_tray(icon, (239, 68, 68))
                    last_tray_rgb = (239, 68, 68)
                state.toast("YABANCI TESPİT EDİLDİ", COL_RED, 2.5)
                log.warning("Yabanci yuz algilandi; bilgisayar kilitlendi.")

            elif partial_detected:
                stranger_frames = max(0, stranger_frames - 1)
                if auth_active:
                    is_present = ((now - last_owner_verified) < RECENT_OWNER_WINDOW) or is_present
                else:
                    is_present = True

            elif not faces:
                if auth_active:
                    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
                    motion = detect_motion(prev_blur_gray, gray)
                    prev_blur_gray = gray
                    is_present = motion and ((now - last_owner_verified) < RECENT_OWNER_WINDOW)
                else:
                    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
                    is_present = detect_motion(prev_blur_gray, gray)
                    prev_blur_gray = gray
            else:
                prev_blur_gray = None

            # ---------------- gaze pause ----------------
            if not away_triggered and not stranger_detected and fullscreen:
                if (not looking_at_screen) and not partial_detected:
                    if gaze_away_start is None:
                        gaze_away_start = now
                    elif (not video_paused_by_gaze) and (now - gaze_away_start) >= GAZE_PAUSE_DELAY:
                        toggle_media_play_pause()
                        video_paused_by_gaze = True
                else:
                    gaze_away_start = None
                    if video_paused_by_gaze:
                        toggle_media_play_pause()
                        video_paused_by_gaze = False
            else:
                gaze_away_start = None

            # ---------------- gestures ----------------
            hand_hud: HudHand | None = None
            hold_progress = 0.0
            primary_hand: HandInfo | None = None

            if (
                state.gestures_enabled
                and gesture_engine.recognizer is not None
                and not away_triggered
                and not stranger_detected
            ):
                hands = gesture_engine.process(frame)
                if hands:
                    primary_hand = max(hands, key=lambda hd: hd.scale)
                    stable = stabilizer.push(primary_hand.kind)
                    fingers = primary_hand.order

                    can_act = (not auth_active) or ((now - last_owner_verified) < 15.0)
                    if can_act:
                        is_present = True

                    palm = primary_hand.landmarks[9]
                    palm_trail.append((now, palm.x, palm.y))

                    get_open_taskbar_windows(taskbar_order)

                    # 1) CIMDIK (PINCH) + CIFT CIMDIK (UYGULAMA KAPATMA MODU)
                    is_pinching = (primary_hand.kind == "PINCH" or primary_hand.pinch_ratio < 0.28)
                    if is_pinching and not was_pinching:
                        pinch_started_at = now
                        pinch_start_palm = (palm.x, palm.y)
                        if can_act and (now - last_quick_pinch_at) <= 1.25:
                            last_quick_pinch_at = 0.0
                            if dragging_window:
                                _mouse_left(False)
                                dragging_window = False
                                drag_anchor_hand = None
                                drag_anchor_cursor = None
                                drag_smooth_xy = None
                            apps = get_open_taskbar_windows(taskbar_order)
                            app_close_until = now + 7.0
                            hold.reset()
                            summary = " | ".join(f"{i+1}:{t[:14]}" for i, (_, t) in enumerate(apps[:5]))
                            state.toast(f"KAPATMA MODU · {summary}" if summary else "KAPATMA MODU (1-5 PARMAK)", COL_RED, 4.5)
                    elif not is_pinching and was_pinching:
                        moved = math.hypot(palm.x - pinch_start_palm[0], palm.y - pinch_start_palm[1])
                        if (now - pinch_started_at) <= 0.60 and moved < 0.09:
                            last_quick_pinch_at = now
                    was_pinching = is_pinching
                    if dragging_window:
                        if not is_pinching:
                            drag_release_frames += 1
                            if drag_release_frames >= 3:
                                _mouse_left(False)
                                dragging_window = False
                                drag_anchor_hand = None
                                drag_anchor_cursor = None
                                drag_smooth_xy = None
                                state.toast("PENCERE BIRAKILDI", COL_GREEN, 1.0)
                        else:
                            drag_release_frames = 0
                            if drag_anchor_hand is not None and drag_anchor_cursor is not None:
                                sw = _user32.GetSystemMetrics(0)
                                sh = _user32.GetSystemMetrics(1)
                                dx = (palm.x - drag_anchor_hand[0]) * sw * 1.85
                                dy = (palm.y - drag_anchor_hand[1]) * sh * 1.85
                                tx = max(0.0, min(float(sw - 1), drag_anchor_cursor[0] + dx))
                                ty = max(0.0, min(float(sh - 1), drag_anchor_cursor[1] + dy))
                                if drag_smooth_xy is None:
                                    drag_smooth_xy = (tx, ty)
                                else:
                                    drag_smooth_xy = (
                                        0.50 * drag_smooth_xy[0] + 0.50 * tx,
                                        0.50 * drag_smooth_xy[1] + 0.50 * ty,
                                    )
                                _mouse_move_abs(int(drag_smooth_xy[0]), int(drag_smooth_xy[1]))
                    elif is_pinching and can_act and now >= app_close_until and (now - last_swipe_time) > 0.5:
                        grabbed = grab_top_window_bar()
                        if grabbed is not None:
                            dragging_window = True
                            drag_release_frames = 0
                            drag_anchor_hand = (palm.x, palm.y)
                            drag_anchor_cursor = grabbed
                            drag_smooth_xy = (float(grabbed[0]), float(grabbed[1]))
                            palm_trail.clear()
                            state.toast("ÇİMDİK · PENCERE TUTULDU", COL_AMBER, 1.2)

                    # 2) ACIK EL HIZLI SAVURMA (AIR SWIPE: SOLA/SAGA YASLA, YUKARI TAM EKRAN, ASAGI KUCULT)
                    if not dragging_window and can_act and (now - last_swipe_time) > 0.85 and len(palm_trail) >= 4:
                        t0, x0, y0 = palm_trail[0]
                        dt_sw = now - t0
                        if 0.08 <= dt_sw <= 0.45 and primary_hand.four_count >= 3:
                            vx = (palm.x - x0) / dt_sw
                            vy = (palm.y - y0) / dt_sw
                            if abs(vx) > 1.35 and abs(vx) > abs(vy) * 1.4:
                                last_swipe_time = now
                                palm_trail.clear()
                                hold.reset()
                                if vx < 0:
                                    _execute_action("snap_left")
                                    state.toast("SAVURMA ← SOLA YASLA", COL_ACCENT, 1.2)
                                    active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_ACCENT))
                                else:
                                    _execute_action("snap_right")
                                    state.toast("SAVURMA → SAĞA YASLA", COL_ACCENT, 1.2)
                                    active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_ACCENT))
                            elif abs(vy) > 1.25 and abs(vy) > abs(vx) * 1.4:
                                last_swipe_time = now
                                palm_trail.clear()
                                hold.reset()
                                if vy < 0:
                                    _execute_action("win_max")
                                    state.toast("SAVURMA ↑ TAM EKRAN", COL_GREEN, 1.2)
                                    active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_GREEN))
                                else:
                                    _execute_action("win_min")
                                    state.toast("SAVURMA ↓ PENCERE KÜÇÜLT", COL_AMBER, 1.2)
                                    active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_AMBER))

                    close_mode_active = (now < app_close_until)
                    close_target_idx = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "OPEN": 5}.get(stable or "")

                    if dragging_window:
                        hold.reset()
                    elif close_mode_active:
                        if stable == "FIST":
                            app_close_until = 0.0
                            hold.reset()
                            state.toast("KAPATMA MODU İPTAL", COL_MUTED, 1.2)
                        elif close_target_idx is not None and can_act:
                            key_name = f"close_app_{close_target_idx}"
                            hold_progress = hold.update(key_name, now, 0.65)
                            if hold.ready(now, 0.65):
                                hold.fired = True
                                app_close_until = 0.0
                                apps = get_open_taskbar_windows(taskbar_order)
                                if close_target_idx <= len(apps):
                                    target_hwnd, target_title = apps[close_target_idx - 1]
                                    close_window_hwnd(target_hwnd)
                                    state.toast(f"KAPATILDI ({close_target_idx}): {target_title[:24]}", COL_RED, 2.0)
                                    active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_RED))
                                    log.info("Cift cimdik ile kapatildi (%d): %s", close_target_idx, target_title)
                                else:
                                    state.toast(f"{close_target_idx}. SIRADA AÇIK SEKME YOK", COL_AMBER, 1.5)
                        else:
                            hold.reset()
                    elif stable in ("THUMB_UP", "THUMB_DOWN"):
                        hold.reset()
                        if (now - last_scroll_time) > 0.09:
                            scroll_page(stable == "THUMB_UP", amount=150)
                            last_scroll_time = now
                    else:
                        pending = HOLD_ACTIONS.get(stable) if stable else None
                        if pending is not None and can_act:
                            action, duration = pending
                            hold_progress = hold.update(stable, now, duration)
                            ready = hold.ready(now, duration)
                            cooldown_ok = now >= cooldowns.get(action, 0.0)
                            if ready and cooldown_ok:
                                hold.fired = True
                                cooldowns[action] = now + ACTION_COOLDOWN[action]
                                if action == "lock":
                                    lock_cooldown_until = now + 2.5
                                _execute_action(action)
                                labels = {
                                    "lock": "KİLİTLENDİ",
                                    "play_pause": "MEDYA DEĞİŞTİ",
                                    "desktop_1": "MASAÜSTÜ 1",
                                    "desktop_2": "MASAÜSTÜ 2",
                                    "desktop_3": "MASAÜSTÜ 3",
                                }
                                state.toast(labels.get(action, action.upper()), COL_ACCENT, 1.5)
                                active_shockwaves.append((now, int(palm.x * w_img), int(palm.y * h_img), COL_ACCENT))
                                log.info("Jest aksiyonu: %s", action)
                        else:
                            hold.reset()

                    if len(hands) == 2:
                        p1 = hands[0].landmarks[9]
                        p2 = hands[1].landmarks[9]
                        d_px = math.hypot((p1.x - p2.x) * w_img, (p1.y - p2.y) * h_img)
                        clap_dist = d_px if clap_dist is None else 0.6 * clap_dist + 0.4 * d_px
                        min_dim = min(w_img, h_img)
                        open_enough = all(hd.four_count >= 2 for hd in hands)
                        if clap_dist > 0.30 * min_dim:
                            hands_apart_at = now
                        elif (
                            clap_dist < 0.11 * min_dim
                            and open_enough
                            and (now - hands_apart_at) < 1.0
                            and (now - last_clap_time) > 2.5
                            and now >= lock_cooldown_until
                        ):
                            last_clap_time = now
                            lock_cooldown_until = now + 2.5
                            lock_windows()
                            state.toast("ALKIŞ → KİLİT", COL_RED, 1.5)
                            log.info("Alkis jesti: kilit.")
                    else:
                        clap_dist = None
                        hands_apart_at = 0.0

                    kind = stable or "NONE"
                    label, hint, color = GESTURE_UI.get(kind, GESTURE_UI["NONE"])
                    if now < app_close_until:
                        apps_now = get_open_taskbar_windows(taskbar_order)
                        if close_target_idx is not None and close_target_idx <= len(apps_now):
                            label = f"{close_target_idx}. UYGULAMAYI KAPAT"
                            hint = f"{apps_now[close_target_idx - 1][1][:26]} ({int(hold_progress * 100)}%)"
                            color = COL_RED
                        else:
                            label = "KAPATMA MODU AKTİF"
                            hint = "1-5 parmak göster · Yumruk: iptal"
                            color = COL_RED
                    elif pending_action := HOLD_ACTIONS.get(kind):
                        hint = f"{int(hold_progress * 100)}% — tutmaya devam edin" if hold_progress > 0 else hint
                    hand_hud = HudHand(label, hint, color, fingers, hold_progress)
                else:
                    if dragging_window:
                        _mouse_left(False)
                        dragging_window = False
                        drag_anchor_hand = None
                        drag_anchor_cursor = None
                        drag_smooth_xy = None
                    stabilizer.reset()
                    hold.reset()
                    clap_dist = None
                    hands_apart_at = 0.0
                    palm_trail.clear()
            else:
                stabilizer.reset()
                hold.reset()

            if away_triggered and (now - away_triggered_at) < 1.5:
                is_present = False

            # fullscreen video: presence is guaranteed (watching without moving)
            if not is_present and not away_triggered and not stranger_detected and fullscreen:
                last_seen_time = now
                is_present = True

            # ---------------- presence state ----------------
            if is_present:
                state.active_seconds += max(0.0, now - last_loop_time)
                last_seen_time = now
                if away_triggered:
                    toggle_mute()
                    toggle_media_play_pause()
                    if state.mode == "screen":
                        set_monitor_power(True)
                    switch_to_desktop(1)
                    away_triggered = False
                    if last_tray_rgb != (34, 197, 94):
                        set_tray(icon, (34, 197, 94))
                        last_tray_rgb = (34, 197, 94)
                status_text = "MASADA"
                status_color = COL_GREEN
                if away_triggered:
                    pass
            else:
                absent_for = now - last_seen_time
                if stranger_detected:
                    status_text = "YABANCI ALGILANDI"
                    status_color = COL_RED
                elif away_triggered:
                    status_text = "BEKLEMEDE"
                    status_color = COL_AMBER
                elif absent_for >= state.timeout:
                    state.away_count += 1
                    toggle_mute()
                    toggle_media_play_pause()
                    if state.mode == "screen":
                        set_monitor_power(False)
                    else:
                        lock_windows()
                    away_triggered = True
                    away_triggered_at = now
                    if last_tray_rgb != (239, 68, 68):
                        set_tray(icon, (239, 68, 68))
                        last_tray_rgb = (239, 68, 68)
                    status_text = "EKRAN KAPALI" if state.mode == "screen" else "KİLİTLİ"
                    status_color = COL_RED
                else:
                    remaining = max(0.0, state.timeout - absent_for)
                    status_text = f"YOK · {remaining:.1f}s"
                    status_color = COL_AMBER

            last_loop_time = now

            if auth_active and tracker.ema is not None:
                score_txt = f"Face ID %{max(0, min(100, int(round(tracker.ema * 100))))}"
            elif state.face_auth:
                score_txt = "Face ID kayıt yok"
            else:
                score_txt = "Face ID kapalı"
            mode_txt = "EKRAN" if state.mode == "screen" else "WIN+L"
            current_detail = f"{score_txt} · {fps_ema:.0f} FPS · {_fmt_clock(state.active_seconds)} · {mode_txt}"
            current_status = status_text
            current_status_color = status_color
            current_faces = face_hud_list
            current_hand = hand_hud

            if state.preview_visible:
                if not preview_open:
                    _make_preview_window(PREVIEW_WINDOW, w_img, h_img)
                    preview_open = True
                out = frame.copy()
                if primary_hand is not None:
                    kcolor = GESTURE_UI.get(primary_hand.kind, GESTURE_UI["NONE"])[2]
                    t_pts = [(int(px_t * w_img), int(py_t * h_img)) for (_, px_t, py_t) in palm_trail]
                    draw_hand_skeleton(
                        out,
                        primary_hand.landmarks,
                        kcolor,
                        phase=scan_phase,
                        trail_pts=t_pts,
                        pinch_ratio=primary_hand.pinch_ratio,
                        hold_progress=hold_progress,
                    )
                active_shockwaves[:] = [sw for sw in active_shockwaves if (now - sw[0]) < 0.55]
                render_waves = [
                    (sw[1], sw[2], (now - sw[0]) / 0.55, sw[3])
                    for sw in active_shockwaves
                ]
                toast = None
                if now < state.toast_until and state.toast_text:
                    toast = (state.toast_text, state.toast_color)
                scene = HudScene(
                    status=current_status,
                    status_color=current_status_color,
                    detail=current_detail,
                    fps=fps_ema,
                    faces=current_faces,
                    hand=current_hand,
                    paused=False,
                    scan_phase=scan_phase,
                    toast=toast,
                    shockwaves=render_waves,
                )
                cv2.imshow(PREVIEW_WINDOW, hud.render(out, scene))
                key = cv2.waitKey(1) & 0xFF
                try:
                    win_closed = cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1
                except cv2.error:
                    win_closed = True
                if win_closed or key in (ord("q"), 27):
                    state.preview_visible = False
                    preview_open = False
                    safe_close_window(PREVIEW_WINDOW)
                elif key in (ord("p"), ord("P")):
                    state.paused = True
                    set_tray(icon, (234, 179, 8))
                elif key in (ord("g"), ord("G")):
                    state.gestures_enabled = not state.gestures_enabled
                elif key in (ord("e"), ord("E")):
                    state.enroll_requested = True
                elif key in (ord("f"), ord("F")):
                    if os.path.exists(OWNER_MODEL_PATH):
                        state.face_auth = not state.face_auth
                elif key in (ord("h"), ord("H")):
                    state.toast("H: yardım · P: duraklat · G: jest · E: kayıt · F: Face ID", COL_ACCENT, 4.0)
            else:
                if preview_open:
                    safe_close_window(PREVIEW_WINDOW)
                    preview_open = False
                cv2.waitKey(1)

            elapsed = time.monotonic() - loop_started
            if elapsed < frame_time:
                time.sleep(frame_time - elapsed)
    except Exception:
        log.exception("Kamera dongusu coktu")
        show_message(
            "DeskGuard AI",
            "Beklenmeyen bir hata oluştu. Ayrıntılar için deskguard.log dosyasına bakın.",
            0x10,
        )
    finally:
        face_engine.close()
        gesture_engine.close()
        try:
            cap.release()
        except Exception:
            pass
        safe_close_window(PREVIEW_WINDOW)
        safe_close_window(ENROLL_WINDOW)
        cv2.destroyAllWindows()
        log.info("Kamera dongusu durdu.")


def run_enrollment_standalone(args) -> int:
    face_engine = FaceEngine()
    if not face_engine.ensure() or face_engine.detector is None or face_engine.recognizer is None:
        log.error("Face ID modelleri yuklenemedi.")
        show_message("DeskGuard AI", "Face ID modelleri yüklenemedi. İnternet bağlantınızı kontrol edin.")
        return 1

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        log.error("Kamera acilamadi.")
        show_message("DeskGuard AI", "Kamera açılamadı.")
        face_engine.close()
        return 1

    hud = HudRenderer()
    enroller = MultiAngleEnroller()
    scan_phase = 0.0
    last_frame_at = time.monotonic()
    fps_ema = 0.0
    _make_preview_window(ENROLL_WINDOW, args.width, args.height)
    success_until = 0.0
    saved = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            dt = max(1e-3, now - last_frame_at)
            last_frame_at = now
            fps_ema = (1 - 0.1) * fps_ema + 0.1 * (1.0 / dt) if fps_ema else 1.0 / dt
            scan_phase += 0.3
            faces = face_engine.detect(frame, use_fallback=False)
            ef = enroller.process(frame, faces, face_engine.recognizer, now)

            if ef.done and not saved:
                saved = enroller.save()
                state_color = COL_GREEN if saved else COL_RED
                state_text = "YÜZ KAYDI TAMAMLANDI" if saved else "KAYIT BAŞARISIZ"
                success_until = now + 1.6
                scene = HudScene(
                    status=state_text,
                    status_color=state_color,
                    detail="Pencere kapaniyor...",
                    fps=fps_ema,
                    faces=[ef.face] if ef.face is not None else [],
                    enrolled=ef.info,
                    scan_phase=scan_phase,
                )
            elif ef.done:
                scene = HudScene(
                    status="YÜZ KAYDI TAMAMLANDI" if saved else "KAYIT BAŞARISIZ",
                    status_color=COL_GREEN if saved else COL_RED,
                    detail="",
                    fps=fps_ema,
                    scan_phase=scan_phase,
                )
            else:
                scene = HudScene(
                    status="FACE ID KAYDI",
                    status_color=COL_ACCENT,
                    detail="İptal: Q / ESC",
                    fps=fps_ema,
                    faces=[ef.face] if ef.face is not None else [],
                    enrolled=ef.info,
                    scan_phase=scan_phase,
                )

            cv2.imshow(ENROLL_WINDOW, hud.render(frame, scene))
            key = cv2.waitKey(1) & 0xFF
            try:
                closed = cv2.getWindowProperty(ENROLL_WINDOW, cv2.WND_PROP_VISIBLE) < 1
            except cv2.error:
                closed = True
            if closed or key in (ord("q"), ord("Q"), 27):
                break
            if saved and now >= success_until:
                break
            if ef.done and not saved:
                time.sleep(1.2)
                break
    finally:
        cap.release()
        face_engine.close()
        cv2.destroyAllWindows()

    if saved:
        log.info("Yuz kaydi tamamlandi -> %s", OWNER_MODEL_PATH)
    return 0 if saved else 1


def run_selftest(args) -> int:
    face_engine = FaceEngine()
    face_engine.ensure()
    gesture_engine = GestureEngine()
    gesture_engine.ensure()
    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        log.error("Selftest: kamera acilamadi.")
        return 1
    hud = HudRenderer()
    scene_phase = 0.0
    frames = 0
    face_frames = 0
    hand_frames = 0
    t_end = time.monotonic() + args.selftest
    t0 = time.monotonic()
    fps_ema = 0.0
    last_t = t0
    try:
        while time.monotonic() < t_end:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            dt = max(1e-3, now - last_t)
            last_t = now
            fps_ema = (1 - 0.1) * fps_ema + 0.1 * (1.0 / dt) if fps_ema else 1.0 / dt
            scene_phase += 0.3
            faces = face_engine.detect(frame, use_fallback=(not face_engine.deep_ok))
            hands = gesture_engine.process(frame)
            frames += 1
            if faces:
                face_frames += 1
            if hands:
                hand_frames += 1
            fh = [
                HudFace(fd.box, "TEST", COL_GREEN)
                for fd in faces[:2]
            ]
            hh = None
            if hands:
                h = max(hands, key=lambda hd: hd.scale)
                label, hint, color = GESTURE_UI.get(h.kind, GESTURE_UI["NONE"])
                hh = HudHand(label, hint, color, h.order, 0.0)
            scene = HudScene(
                status="SELFTEST",
                status_color=COL_ACCENT,
                detail=f"{fps_ema:.0f} FPS",
                fps=fps_ema,
                faces=fh,
                hand=hh,
                scan_phase=scene_phase,
            )
            out = hud.render(frame, scene)
            assert out.shape == frame.shape
    finally:
        cap.release()
        face_engine.close()
        gesture_engine.close()
    dur = time.monotonic() - t0
    log.info(
        "Selftest bitti: %d kare / %.1fs (%.1f FPS) | yuzlu kare: %d | elli kare: %d",
        frames,
        dur,
        frames / max(dur, 1e-6),
        face_frames,
        hand_frames,
    )
    return 0


def main() -> int:
    setup_logging()
    enable_dpi_awareness()

    parser = argparse.ArgumentParser(description="DeskGuard AI - Face ID ve jest kontrol sistemi.")
    parser.add_argument("--timeout", type=float, default=3.0, help="Hareketsizlikte bekleme suresi (sn)")
    parser.add_argument("--mode", choices=["lock", "screen"], default="screen", help="screen: ekrani kapat, lock: Win+L")
    parser.add_argument("--camera", type=int, default=0, help="Kamera indeksi")
    parser.add_argument("--width", type=int, default=1280, help="Kamera genisligi")
    parser.add_argument("--height", type=int, default=720, help="Kamera yuksekligi")
    parser.add_argument("--fps", type=float, default=30.0, help="Hedef FPS")
    parser.add_argument("--similarity", type=float, default=0.38, help="Yuz benzerlik esigi (0.30-0.55)")
    parser.add_argument("--preview", action="store_true", help="Kamera onizlemesini ac")
    parser.add_argument("--enroll", action="store_true", help="5 acili Face ID kaydi baslat")
    parser.add_argument("--no-gestures", action="store_true", help="El jestlerini kapat")
    parser.add_argument("--selftest", type=float, default=0.0, help="Pencere acmadan N sn test calistir")
    args = parser.parse_args()

    log.info("DeskGuard AI baslatiliyor (mod=%s, timeout=%.1fs)", args.mode, args.timeout)

    mutex = acquire_instance_mutex()
    if mutex is None:
        if args.enroll:
            try:
                with open(ENROLL_REQUEST_PATH, "w", encoding="utf-8") as f:
                    f.write(str(int(time.time())))
                show_message(
                    "DeskGuard AI",
                    "Uygulama çalışıyor. Yüz kaydı isteği gönderildi; kamera penceresi birazdan açılacak.",
                )
            except OSError:
                show_message("DeskGuard AI", "Çalışan uygulamaya istek gönderilemedi.")
            return 0
        show_message(
            "DeskGuard AI",
            "Uygulama zaten çalışıyor. Sistem tepsisi simgesinden erişebilirsiniz.",
        )
        return 0

    try:
        if args.selftest > 0:
            return run_selftest(args)

        if args.enroll:
            return run_enrollment_standalone(args)

        has_profile = os.path.exists(OWNER_MODEL_PATH)
        state = AppState(
            mode=args.mode,
            timeout=args.timeout,
            face_auth=has_profile,
            sim_threshold=args.similarity,
        )
        state.gestures_enabled = not args.no_gestures
        state.preview_visible = args.preview

        def on_toggle_pause(icon, item):
            state.paused = not state.paused
            set_tray(icon, (234, 179, 8) if state.paused else (34, 197, 94))

        def on_toggle_mode(icon, item):
            state.mode = "lock" if state.mode == "screen" else "screen"

        def on_toggle_face_auth(icon, item):
            if not os.path.exists(OWNER_MODEL_PATH):
                state.enroll_requested = True
            else:
                state.face_auth = not state.face_auth

        def on_toggle_gestures(icon, item):
            state.gestures_enabled = not state.gestures_enabled

        def on_enroll_face(icon, item):
            state.enroll_requested = True

        def on_toggle_preview(icon, item):
            state.preview_visible = not state.preview_visible

        def on_exit(icon, item):
            state.running = False
            icon.stop()

        def format_stats(_item) -> str:
            return f"Bugün: {_fmt_duration(state.active_seconds)} · {state.away_count} kalkış"

        menu = pystray.Menu(
            pystray.MenuItem(format_stats, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(lambda item: "Devam Et" if state.paused else "Duraklat", on_toggle_pause),
            pystray.MenuItem(
                lambda item: "Kamerayı Gizle" if state.preview_visible else "Kamerayı Göster",
                on_toggle_preview,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda item: f"El Hareketleri: {'Açık' if state.gestures_enabled else 'Kapalı'}",
                on_toggle_gestures,
            ),
            pystray.MenuItem(
                lambda item: f"Face ID: {'Açık' if state.face_auth else 'Kapalı'}",
                on_toggle_face_auth,
            ),
            pystray.MenuItem(
                lambda item: f"Mod: {'Ekran' if state.mode == 'screen' else 'Win+L Kilit'}",
                on_toggle_mode,
            ),
            pystray.MenuItem("Yüzü Kaydet (5 Açı)", on_enroll_face),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Çıkış", on_exit),
        )

        icon = pystray.Icon(
            "deskguard-ai",
            create_tray_image((34, 197, 94)),
            "DeskGuard AI",
            menu,
        )
        worker = threading.Thread(target=camera_loop, args=(args, state, icon), daemon=True)
        worker.start()
        icon.run()
        state.running = False
        return 0
    finally:
        try:
            _kernel32.CloseHandle(mutex)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())

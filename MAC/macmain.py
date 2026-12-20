#!/usr/bin/env python3

import argparse
import logging
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "macmodels"
OWNER_PROFILE = MODELS_DIR / "owner_face.npz"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
GESTURE_MODEL = MODELS_DIR / "gesture_recognizer.task"
LOG_PATH = BASE_DIR / "macdeskguard.log"


def setup_logging():
    LOG_PATH.touch(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
    )


def run_applescript(source: str):
    subprocess.run(["osascript", "-e", source], check=False)


def lock_mac():
    candidates = [
        "/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession",
        "/usr/bin/osascript",
    ]
    if os.path.exists(candidates[0]):
        subprocess.run([candidates[0], "-suspend"], check=False)
    else:
        send_key(12, "control down, command down")


def screen_sleep():
    subprocess.run(["pmset", "displaysleepnow"], check=False)


def send_key(key_code: int, modifiers: str = ""):
    mod = f' using {{{modifiers}}}' if modifiers else ""
    run_applescript(
        f'tell application "System Events" to key code {key_code}{mod}'
    )


def switch_desktop(direction: int):
    send_key(124 if direction > 0 else 123, "control down")


def scroll(direction: int):
    send_key(126 if direction > 0 else 125)


def task_view():
    send_key(126, "control down")


def show_desktop():
    send_key(103, "command down")


class FaceEngine:
    def __init__(self):
        self.detector = None
        self.recognizer = None

    def ensure(self):
        if not YUNET_MODEL.exists() or not SFACE_MODEL.exists():
            logging.error("Face modelleri macmodels/ altında bulunamadi.")
            return False
        try:
            yunet = np.fromfile(str(YUNET_MODEL), dtype=np.uint8)
            sface = np.fromfile(str(SFACE_MODEL), dtype=np.uint8)
            empty = np.empty(0, dtype=np.uint8)
            self.detector = cv2.FaceDetectorYN.create("onnx", yunet, empty, (320, 320), 0.7, 0.3, 5000)
            self.recognizer = cv2.FaceRecognizerSF.create("onnx", sface, empty)
            return True
        except cv2.error as exc:
            logging.error("Face motoru acilamadi: %s", exc)
            return False

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        ok, faces = self.detector.detect(frame)
        return faces if ok and faces is not None else np.empty((0, 15), dtype=np.float32)

    def feature(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned)
        feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(feature)
        return feature / norm if norm else feature


class GestureEngine:
    def __init__(self):
        self.recognizer = None

    def ensure(self):
        if not GESTURE_MODEL.exists():
            logging.error("Jest modeli macmodels/ altında bulunamadi.")
            return False
        try:
            options = mp.tasks.vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(GESTURE_MODEL)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2,
            )
            self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)
            return True
        except Exception as exc:
            logging.error("Jest motoru acilamadi: %s", exc)
            return False

    def recognize(self, frame, timestamp_ms):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.recognizer.recognize_for_video(image, timestamp_ms)
        if not result.gestures:
            return []
        return [gesture[0].category_name for gesture in result.gestures if gesture]


def load_owner():
    if not OWNER_PROFILE.exists():
        return None
    try:
        with np.load(OWNER_PROFILE) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32).reshape(-1, 128)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1
        return embeddings / norms
    except Exception as exc:
        logging.error("Yüz profili okunamadi: %s", exc)
        return None


def enroll(args):
    face = FaceEngine()
    if not face.ensure():
        return 1
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logging.error("Kamera acilamadi.")
        return 1

    embeddings = []
    logging.info("Yüz kaydı başlıyor. Kameraya bakın ve başınızı hafifçe çevirin.")
    while len(embeddings) < args.samples:
        ok, frame = cap.read()
        if not ok:
            continue
        faces = face.detect(frame)
        if len(faces):
            embeddings.append(face.feature(frame, faces[0]))
            cv2.putText(frame, f"{len(embeddings)} / {args.samples}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("MacDeskGuard - Yuz Kaydi", frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            cap.release()
            cv2.destroyAllWindows()
            return 130
        time.sleep(0.08)

    embeddings = np.asarray(embeddings, dtype=np.float32)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OWNER_PROFILE, embeddings=embeddings)
    cap.release()
    cv2.destroyAllWindows()
    logging.info("Yüz profili kaydedildi: %s", OWNER_PROFILE)
    return 0


def execute_gesture(name):
    name = name.lower()
    if name in ("closed_fist", "fist"):
        lock_mac()
    elif name in ("open_palm", "open"):
        send_key(100)  # F8 on many Mac keyboards; media behavior depends on keyboard settings.
    elif name in ("pointing_up", "one"):
        switch_desktop(-1)
    elif name in ("victory", "two"):
        switch_desktop(1)
    elif name in ("thumb_up",):
        scroll(1)
    elif name in ("thumb_down",):
        scroll(-1)


def run(args):
    setup_logging()
    face = FaceEngine()
    face_ok = face.ensure()
    owner = load_owner() if face_ok else None
    gesture = GestureEngine()
    gesture_ok = gesture.ensure() and not args.no_gestures

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        logging.error("Kamera acilamadi.")
        return 1

    last_action = 0
    absent_since = None
    stranger_since = None
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        now = time.monotonic()
        faces = face.detect(frame) if face_ok else np.empty((0, 15), dtype=np.float32)

        if len(faces):
            absent_since = None
            if owner is not None:
                feature = face.feature(frame, faces[0]).reshape(1, -1)
                scores = (feature @ owner.T).reshape(-1)
                is_owner = float(scores.max()) >= args.similarity
                if is_owner:
                    stranger_since = None
                else:
                    stranger_since = stranger_since or now
                    if now - stranger_since >= 1.5:
                        lock_mac()
                        stranger_since = now + 10
        else:
            stranger_since = None
            absent_since = absent_since or now
            if now - absent_since >= args.timeout:
                if args.mode == "lock":
                    lock_mac()
                else:
                    screen_sleep()
                absent_since = now

        if gesture_ok and now - last_action >= args.action_cooldown:
            names = gesture.recognize(frame, int(now * 1000))
            if names:
                execute_gesture(names[0])
                logging.info("Jest aksiyonu: %s", names[0])
                last_action = now

        if args.preview:
            cv2.imshow("MacDeskGuard", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

        time.sleep(0.01)

    cap.release()
    cv2.destroyAllWindows()
    return 0


def parser():
    p = argparse.ArgumentParser(description="MacDeskGuard")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--timeout", type=float, default=3.0)
    p.add_argument("--mode", choices=("screen", "lock"), default="screen")
    p.add_argument("--similarity", type=float, default=0.38)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--no-gestures", action="store_true")
    p.add_argument("--action-cooldown", type=float, default=1.3)
    p.add_argument("--enroll", action="store_true")
    p.add_argument("--samples", type=int, default=40)
    return p


def main():
    setup_logging()
    args = parser().parse_args()
    if args.enroll:
        return enroll(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

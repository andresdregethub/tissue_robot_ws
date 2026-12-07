"""Achoo Bot - sneeze monitor (runs in WSL / Ubuntu).

Receives microphone audio (port 9998) and webcam frames (port 9999) from the
Windows senders, and fuses two cues:

  * AUDIO : YAMNet "Sneeze" score on a rolling window of microphone audio
  * VISION: a hand covering the nose/mouth region (MediaPipe face + hand)

When an audio sneeze event and a hand-at-face sample fall within a short time
window of each other, the monitor
  1. writes `sneeze.flag` (atomically) for the MuJoCo arm script, containing the
     normalised image position of the hand ("hx hy"), and
  2. publishes /perception/sneeze_detected = True on ROS 2 (optional).

Everything is configurable with environment variables (see SETTINGS).
Window keys:  Q = quit,  S = simulate a sneeze (no sound / hand needed).
"""
import csv
import os
import queue
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:  # keep YAMNet from starving MediaPipe of CPU
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# ==========================================================
# 1. SETTINGS
# ==========================================================

def env_float(name, default):
    return float(os.environ.get(name, default))


def env_bool(name, default):
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes")


HERE = Path(__file__).resolve().parent

HOST = "0.0.0.0"
CAMERA_PORT = int(os.environ.get('CAMERA_PORT',9999))
AUDIO_PORT = int(os.environ.get('AUDIO_PORT',9998))

FACE_MODEL = Path(os.environ.get("FACE_MODEL", HERE / "src" / "vision_system" / "models" / "face_landmarker.task"))
HAND_MODEL = Path(os.environ.get("HAND_MODEL", HERE / "src" / "vision_system" / "models" / "hand_landmarker.task"))
YAMNET_HANDLE = os.environ.get("YAMNET_HANDLE", "https://tfhub.dev/google/yamnet/1")

# Where the arm script looks for its trigger. Must be the SAME file the arm
# script watches (its folder + "sneeze.flag"). Set SNEEZE_FLAG_PATH!
SNEEZE_FLAG_PATH = os.environ.get("SNEEZE_FLAG_PATH", str(HERE / "sneeze.flag"))
WRITE_LEGACY_FLAG = env_bool('WRITE_LEGACY_FLAG', True)

# --- audio ---
SAMPLE_RATE = 16000
CHUNK_SAMPLES = SAMPLE_RATE // 2            # 0.5 s per network chunk
CHUNK_BYTES = CHUNK_SAMPLES * 2             # int16
BUFFER_SECONDS = 2.0
BUFFER_SAMPLES = int(SAMPLE_RATE * BUFFER_SECONDS)
YAMNET_HOP = 0.48
YAMNET_WINDOW = 0.96

# TUNE THIS: re-run evaluate_audio.py (stereo-fixed) and pick a value from the
# new sneeze_maximum numbers. 0.75 caught only ~10% of sneezes in the old data.
SNEEZE_THRESHOLD = env_float("SNEEZE_THRESHOLD", 0.05)
AUDIO_COOLDOWN = env_float("AUDIO_COOLDOWN", 5.0)
# Optional: ignore a frame where Cough scores higher than Sneeze. Some real
# sneezes also trigger Cough, so test on your clips before enabling.
REJECT_IF_COUGH_DOMINANT = env_bool("REJECT_IF_COUGH_DOMINANT", False)
AUDIO_STALE_SECONDS = 3.0

# --- vision ---
NUM_FACES = 3
NUM_HANDS = 2
HAND_KEY_POINTS = (9, 4, 8, 12, 16, 20)     # palm + fingertips
MIN_POINTS_IN_ROI = 2
MAX_HAND_TO_FACE_WIDTH = 2.5                # bigger = hand is near the lens
ROI_MEMORY_SECONDS = 1.0                    # keep mouth region if the face vanishes

# --- fusion ---
HAND_BEFORE_SECONDS = env_float("HAND_BEFORE_SECONDS", 2.0)
HAND_AFTER_SECONDS = env_float("HAND_AFTER_SECONDS", 2.0)
FIRE_COOLDOWN = env_float("FIRE_COOLDOWN", 3.0)
# "both" = audio AND hand required, "audio_only" = fire on sound alone (testing)
FUSION_MODE = os.environ.get("FUSION_MODE", "both")

# --- misc ---
SHOW_WINDOW = env_bool("SHOW_WINDOW", True)
AUDIO_VERBOSE = env_bool("AUDIO_VERBOSE", False)
USE_ROS = env_bool("USE_ROS", True)
ROS_PUBLISH_INTERVAL = 0.2


# ==========================================================
# 2. NETWORK HELPER
# ==========================================================

def receive_exactly(connection, amount):
    """Read exactly `amount` bytes, or return None if the link drops."""
    data = bytearray()
    while len(data) < amount:
        try:
            packet = connection.recv(amount - len(data))
        except (socket.timeout, OSError):
            return None
        if not packet:
            return None
        data.extend(packet)
    return bytes(data)


def make_server(port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, port))
    server.listen(1)
    server.settimeout(1.0)          # lets threads notice the stop event
    return server


# ==========================================================
# 3. AUDIO THREAD
# ==========================================================

class AudioState:
    def __init__(self):
        self.lock = threading.Lock()
        self.score = 0.0
        self.last_update = float("-inf")
        self.events = queue.Queue()

    def alive(self):
        with self.lock:
            return time.monotonic() - self.last_update < AUDIO_STALE_SECONDS

    def current_score(self):
        with self.lock:
            return self.score if time.monotonic() - self.last_update < AUDIO_STALE_SECONDS else 0.0


def load_yamnet():
    model = hub.load(YAMNET_HANDLE)
    class_map = model.class_map_path().numpy().decode("utf-8")
    with open(class_map, "r", encoding="utf-8") as file:
        names = [row["display_name"] for row in csv.DictReader(file)]
    model(tf.zeros(BUFFER_SAMPLES, dtype=tf.float32))      # warm-up (first call is slow)
    return model, names.index("Sneeze"), names.index("Cough")


def audio_worker(stop, state):
    try:
        print("[AUDIO] Loading YAMNet...")
        yamnet, sneeze_i, cough_i = load_yamnet()
    except Exception as error:      # noqa: BLE001 - report and keep the rest alive
        print(f"[AUDIO] Could not load YAMNet: {error}")
        print("[AUDIO] Audio detection is DISABLED (needs internet on first run).")
        return

    server = make_server(AUDIO_PORT)
    print(f"[AUDIO] Ready. Listening on port {AUDIO_PORT}.")

    buffer = deque(maxlen=BUFFER_SAMPLES)
    last_event = float("-inf")

    while not stop.is_set():
        try:
            connection, address = server.accept()
        except socket.timeout:
            continue

        print(f"[AUDIO] Microphone connected: {address}")
        connection.settimeout(5.0)
        buffer.clear()

        with connection:
            while not stop.is_set():
                packet = receive_exactly(connection, CHUNK_BYTES)
                if packet is None:
                    print("[AUDIO] Microphone disconnected.")
                    break

                chunk = np.frombuffer(packet, dtype=np.int16).astype(np.float32) / 32768.0
                buffer.extend(chunk)
                if len(buffer) < BUFFER_SAMPLES:
                    continue

                try:
                    waveform = np.asarray(buffer, dtype=np.float32)
                    scores, _, _ = yamnet(tf.constant(waveform))
                    frames = scores.numpy()
                except Exception as error:  # noqa: BLE001
                    print(f"[AUDIO] Inference error: {error}")
                    continue

                now = time.monotonic()
                sneeze_scores = frames[:, sneeze_i]
                best = int(np.argmax(sneeze_scores))
                score = float(sneeze_scores[best])
                cough_at_best = float(frames[best, cough_i])

                with state.lock:
                    state.score = score
                    state.last_update = now

                if AUDIO_VERBOSE or score >= 0.1:
                    print(f"[AUDIO] sneeze={score:.3f} cough={cough_at_best:.3f}")

                is_sneeze = score >= SNEEZE_THRESHOLD
                if REJECT_IF_COUGH_DOMINANT and cough_at_best > score:
                    is_sneeze = False

                if is_sneeze and now - last_event >= AUDIO_COOLDOWN:
                    last_event = now
                    # centre of the best YAMNet frame, in monotonic time
                    event_time = now - BUFFER_SECONDS + best * YAMNET_HOP + YAMNET_WINDOW / 2
                    state.events.put({"t": event_time, "score": score})
                    print(f"[AUDIO] *** SNEEZE SOUND *** score={score:.3f}")

    server.close()


# ==========================================================
# 4. CAMERA THREAD (keeps only the NEWEST frame)
# ==========================================================

class LatestFrame:
    def __init__(self):
        self.condition = threading.Condition()
        self.item = None
        self.connected = False

    def put(self, item):
        with self.condition:
            self.item = item
            self.condition.notify()

    def get(self, timeout):
        with self.condition:
            if self.item is None:
                self.condition.wait(timeout)
            item, self.item = self.item, None
            return item


def camera_worker(stop, box):
    server = make_server(CAMERA_PORT)
    print(f"[CAMERA] Listening on port {CAMERA_PORT}.")

    while not stop.is_set():
        try:
            connection, address = server.accept()
        except socket.timeout:
            continue

        print(f"[CAMERA] Webcam connected: {address}")
        connection.settimeout(5.0)
        box.connected = True

        with connection:
            while not stop.is_set():
                header = receive_exactly(connection, 4)
                if header is None:
                    break
                size = struct.unpack("!I", header)[0]
                if size <= 0 or size > 10_000_000:
                    print("[CAMERA] Invalid frame size, dropping connection.")
                    break
                data = receive_exactly(connection, size)
                if data is None:
                    break
                box.put((time.monotonic(), data))

        box.connected = False
        print("[CAMERA] Webcam disconnected.")

    server.close()


# ==========================================================
# 5. VISION
# ==========================================================

MOUTH_POINTS = (1, 61, 291, 13, 14, 152)   # nose tip, mouth corners, lips, chin


class Vision:
    def __init__(self):
        for path in (FACE_MODEL, HAND_MODEL):
            if not path.is_file():
                raise FileNotFoundError(f"Missing MediaPipe model: {path}")

        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=NUM_FACES))
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=NUM_HANDS))

        self.previous_ts = 0
        self.rois = []                 # [(x1, y1, x2, y2, face_width)]
        self.rois_time = float("-inf")
        self.hand_samples = deque()    # (time, palm_x, palm_y)

    def close(self):
        self.face.close()
        self.hand.close()

    @staticmethod
    def mouth_roi(landmarks, width, height):
        pts = np.array([(p.x * width, p.y * height) for p in landmarks])
        face_w = float(pts[:, 0].max() - pts[:, 0].min())
        m = pts[list(MOUTH_POINTS)]
        span_x = m[:, 0].max() - m[:, 0].min()
        span_y = m[:, 1].max() - m[:, 1].min()
        x1 = max(0, int(m[:, 0].min() - 0.40 * span_x))
        x2 = min(width - 1, int(m[:, 0].max() + 0.40 * span_x))
        y1 = max(0, int(m[:, 1].min() - 0.15 * span_y))
        y2 = min(height - 1, int(m[:, 1].max() + 0.15 * span_y))
        return x1, y1, x2, y2, face_w

    def process(self, image, recv_time):
        """Run face + hand detection. Returns (annotated, faces, hands, hand_near)."""
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp = max(int(time.monotonic() * 1000), self.previous_ts + 1)
        self.previous_ts = timestamp

        faces = self.face.detect_for_video(mp_image, timestamp)
        hands = self.hand.detect_for_video(mp_image, timestamp)

        face_count = len(faces.face_landmarks)
        hand_count = len(hands.hand_landmarks)

        if face_count:
            self.rois = [self.mouth_roi(lm, width, height) for lm in faces.face_landmarks]
            self.rois_time = recv_time
        elif recv_time - self.rois_time > ROI_MEMORY_SECONDS:
            self.rois = []          # a covered face keeps its last mouth region briefly

        hand_near = False
        for landmarks in hands.hand_landmarks:
            pts = [(p.x * width, p.y * height) for p in landmarks]
            hand_w = max(x for x, _ in pts) - min(x for x, _ in pts)
            near_this = False

            for (x1, y1, x2, y2, face_w) in self.rois:
                inside = sum(1 for i in HAND_KEY_POINTS
                             if x1 <= pts[i][0] <= x2 and y1 <= pts[i][1] <= y2)
                if inside >= MIN_POINTS_IN_ROI and hand_w <= MAX_HAND_TO_FACE_WIDTH * max(face_w, 1.0):
                    near_this = True
                    break

            if near_this:
                hand_near = True
                self.hand_samples.append((recv_time, landmarks[9].x, landmarks[9].y))

            for x, y in pts:
                cv2.circle(image, (int(x), int(y)), 3, (0, 0, 255) if near_this else (0, 255, 0), -1)

        while self.hand_samples and recv_time - self.hand_samples[0][0] > 10.0:
            self.hand_samples.popleft()

        color = (0, 0, 255) if hand_near else (0, 165, 255)
        for (x1, y1, x2, y2, _) in self.rois:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        return image, face_count, hand_count, hand_near

    def nearest_hand_sample(self, event_time):
        """Closest hand-at-face sample within the fusion window, or None."""
        best = None
        for sample in self.hand_samples:
            offset = sample[0] - event_time
            if -HAND_BEFORE_SECONDS <= offset <= HAND_AFTER_SECONDS:
                if best is None or abs(offset) < abs(best[0] - event_time):
                    best = sample
        return best


# ==========================================================
# 6. OUTPUTS: ARM FLAG FILE + ROS 2
# ==========================================================

def write_sneeze_flag(hx=None, hy=None):
    """Atomic write so the arm script never reads a half-written file."""
    tmp = SNEEZE_FLAG_PATH + ".tmp"
    with open(tmp, "w") as file:
        file.write("" if hx is None else f"{hx:.4f} {hy:.4f}")
    os.replace(tmp, SNEEZE_FLAG_PATH)


class RosBridge:
    """Optional ROS 2 publishers. Silently disabled if rclpy is unavailable."""

    def __init__(self):
        self.ok = False
        if not USE_ROS:
            return
        try:
            import rclpy
            from std_msgs.msg import Bool, Float32
            rclpy.init()
            self.rclpy, self.Bool, self.Float32 = rclpy, Bool, Float32
            self.node = rclpy.create_node("achoobot_perception")
            make = self.node.create_publisher
            self.pub = {
                "face": make(Bool, "/perception/face_detected", 10),
                "hand": make(Bool, "/perception/hand_near_face", 10),
                "score": make(Float32, "/perception/sneeze_score", 10),
                "audio_alive": make(Bool, "/perception/audio_alive", 10),
                "event": make(Bool, "/perception/sneeze_detected", 10),
            }
            self.ok = True
            print("[ROS 2] Perception node ready.")
        except Exception as error:      # noqa: BLE001
            print(f"[ROS 2] Disabled ({error}).")

    def status(self, face, hand, score, audio_alive):
        if not self.ok:
            return
        self.pub["face"].publish(self.Bool(data=bool(face)))
        self.pub["hand"].publish(self.Bool(data=bool(hand)))
        self.pub["score"].publish(self.Float32(data=float(score)))
        self.pub["audio_alive"].publish(self.Bool(data=bool(audio_alive)))

    def event(self):
        if self.ok:
            self.pub["event"].publish(self.Bool(data=True))
            # Ordered pulse on the same publisher: rearm the rising-edge bridge.
            self.pub["event"].publish(self.Bool(data=False))

    def close(self):
        if self.ok:
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()


# ==========================================================
# 7. MAIN LOOP
# ==========================================================

def put_text(image, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(image, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    print("========================================")
    print("       ACHOO BOT - SNEEZE MONITOR")
    print("========================================")
    print(f"Fusion mode: {FUSION_MODE} | sneeze threshold: {SNEEZE_THRESHOLD}")
    print(f"Arm flag file: {SNEEZE_FLAG_PATH}")

    stop = threading.Event()
    audio = AudioState()
    frames = LatestFrame()

    ros = RosBridge()
    detectors = Vision()

    threading.Thread(target=audio_worker, args=(stop, audio), daemon=True).start()
    threading.Thread(target=camera_worker, args=(stop, frames), daemon=True).start()

    show = SHOW_WINDOW
    pending = []                      # audio events waiting for a hand sample
    last_fire = float("-inf")
    banner_until = 0.0
    last_publish = 0.0
    last_image = None
    face_count = hand_count = 0
    hand_near = False

    def fire(reason, sample):
        nonlocal last_fire, banner_until
        now = time.monotonic()
        if now - last_fire < FIRE_COOLDOWN:
            return
        last_fire = now
        banner_until = now + 3.0
        if WRITE_LEGACY_FLAG:
            if sample is not None:
                write_sneeze_flag(sample[1], sample[2])
            else:
                write_sneeze_flag()
        ros.event()
        print("\n========================================")
        print(f"*** SNEEZE DETECTED ({reason}) ***")
        print("Sent to arm:", "hand position " + f"{sample[1]:.2f},{sample[2]:.2f}" if sample else "no position")
        print("========================================\n")

    try:
        while True:
            item = frames.get(timeout=0.05)
            if item is not None:
                recv_time, data = item
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    last_image, face_count, hand_count, hand_near = detectors.process(image, recv_time)

            # pick up new audio events
            while True:
                try:
                    pending.append(audio.events.get_nowait())
                except queue.Empty:
                    break

            now = time.monotonic()
            for event in list(pending):
                sample = detectors.nearest_hand_sample(event["t"])
                if sample is not None:
                    fire("audio + hand at face", sample)
                    pending.remove(event)
                elif FUSION_MODE == "audio_only":
                    fire("audio only", None)
                    pending.remove(event)
                elif now > event["t"] + HAND_AFTER_SECONDS:
                    print("[FUSION] Sneeze sound without a hand at the face - ignored.")
                    pending.remove(event)

            if now - last_publish >= ROS_PUBLISH_INTERVAL:
                ros.status(face_count > 0, hand_near, audio.current_score(), audio.alive())
                last_publish = now

            if show and last_image is not None:
                view = last_image.copy()
                if not frames.connected:
                    put_text(view, "CAMERA DISCONNECTED", 25, (0, 0, 255))
                put_text(view, f"Faces: {face_count}  Hands: {hand_count}  "
                               f"{'HAND AT FACE' if hand_near else 'no hand at face'}", 50, (0, 255, 255))
                put_text(view, f"Sneeze score: {audio.current_score():.2f} "
                               f"(thr {SNEEZE_THRESHOLD})  audio {'OK' if audio.alive() else 'NO SIGNAL'}",
                         75, (255, 255, 0))
                put_text(view, 'S: manual trigger | Q: quit', 100, (255,255,255), .5)
                if now < banner_until:
                    put_text(view, "SNEEZE DETECTED - TISSUE ON ITS WAY", 115, (0, 0, 255), 0.8)
                try:
                    cv2.imshow("Achoo Bot - Monitor", view)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("[DISPLAY] No display available - continuing headless "
                          "(set SHOW_WINDOW=0 to silence this).")
                    show = False
                    key = 255
                if key == ord("q"):
                    break
                if key == ord("s"):
                    fire("manual test key", None)
    except KeyboardInterrupt:
        print("\nStopping Achoo Bot monitor...")
    finally:
        stop.set()
        detectors.close()
        ros.close()
        cv2.destroyAllWindows()
        print("Monitor stopped.")


if __name__ == "__main__":
    sys.exit(main())

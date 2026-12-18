import cv2
import time
import numpy as np
import threading
import serial
from ultralytics import YOLO
from collections import deque
import os
import platform
import random

# -------------------------
# CONFIG
# -------------------------
CAP_DEVICE = 0
HISTORY_LEN = 3
MOTION_BIN_TH = 30
MOTION_THRESHOLD = 1500
RED_BUFFER_TIME = 0.5
ROI_SIZE = (64, 64)
SERIAL_PORT = "/dev/tty.usbmodem11301"
BAUD_RATE = 9600
RED_AUDIO = "audio.mp3"

# -------------------------
# SOUND HELPERS
# -------------------------
def play_sound(file_or_text):
    """Play a sound file or speak a word."""
    try:
        if os.path.exists(file_or_text):
            if platform.system() == "Darwin":
                os.system(f"afplay '{file_or_text}' &")
            elif platform.system() == "Windows":
                import winsound
                winsound.PlaySound(file_or_text, winsound.SND_FILENAME)
            else:
                os.system(f"aplay '{file_or_text}' &")
        else:
            if platform.system() == "Darwin":
                os.system(f"say '{file_or_text}' &")
            else:
                print(f"🔊 {file_or_text}")
    except Exception as e:
        print("Sound error:", e)


def play_alert(pid):
    """Announce when a player is out."""
    message = f"Player {pid} is out"
    print(f"🔊 {message}")
    play_sound(message)

# -------------------------
# SERIAL HANDLER
# -------------------------
class SerialSender(threading.Thread):
    def __init__(self, port, baud):
        super().__init__(daemon=True)
        self.port_name = port
        self.baud = baud
        self.running = True
        self.lock = threading.Lock()
        self.queue = []
        self.serial_conn = None
        self.connect()

    def connect(self):
        try:
            self.serial_conn = serial.Serial(self.port_name, self.baud, timeout=1)
            print(f"🔌 Serial connected on {self.port_name}")
        except Exception as e:
            print(f"⚠️ Could not open serial port {self.port_name}: {e}")
            self.serial_conn = None

    def send(self, data):
        with self.lock:
            self.queue.append(data)

    def run(self):
        while self.running:
            if self.serial_conn is None or not self.serial_conn.is_open:
                self.connect()
                time.sleep(2)
                continue

            to_send = None
            with self.lock:
                if self.queue:
                    to_send = self.queue.pop(0)

            if to_send:
                try:
                    self.serial_conn.write(to_send.encode())
                    print(f"📤 Sent '{to_send}' over serial.")
                except Exception as e:
                    print("Serial write error:", e)
                    self.serial_conn = None
            time.sleep(0.1)

    def close(self):
        self.running = False
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()


serial_thread = SerialSender(SERIAL_PORT, BAUD_RATE)
serial_thread.start()

# -------------------------
# MODEL + CAMERA
# -------------------------
print("Loading YOLO and initializing camera...")
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(CAP_DEVICE, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
time.sleep(1.0)
ret, _ = cap.read()
if not ret:
    print("❌ Could not access camera.")
    cap.release()
    exit(1)

players = {}
state = "GREEN"
red_start_time = None
red_music_playing = False
moved_players = []  # store players who moved

print("🎮 Red Light, Green Light Game started!")
print("👉 Controls: [T]=Toggle Light, [R]=Reset, [Q]=Quit")

# -------------------------
# HELPER: Sequential Servo Animation
# -------------------------
def handle_multiple_outs(players_list):
    for p in players_list:
        if p == 0:
            angle = "225"
        elif p == 1:
            angle = "180"
        elif p == 2:
            angle = "135"
        else:
            continue
        print(f"🎯 Showing servo angle {angle}° for Player {p}")
        serial_thread.send(angle)
        time.sleep(2)  # hold 2 sec for each player
    serial_thread.send("180")
    print("↩️ Servo returned to 180° (RED default)")

# -------------------------
# MAIN LOOP
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Lost camera feed.")
        break

    frame_disp = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    results = model(frame, verbose=False)
    detections = []
    if len(results) > 0:
        boxes = results[0].boxes
        arr = boxes.data.cpu().numpy() if hasattr(boxes, "data") else []
        for det in arr:
            x1, y1, x2, y2, conf, cls = det
            if int(cls) != 0:
                continue
            detections.append((int(x1), int(y1), int(x2), int(y2)))

    # ✅ Always assign IDs by X position (Left=0, Middle=1, Right=2)
    detections = sorted(detections, key=lambda b: (b[0] + b[2]) / 2)
    matched = {i: det for i, det in enumerate(detections[:3])}

    current_players = {}
    timestamp = time.time()

    # 🎵 Handle background music
    if state == "RED":
        if not red_music_playing:
            red_music_playing = True
            threading.Thread(target=play_sound, args=(RED_AUDIO,), daemon=True).start()
        if red_start_time is None:
            red_start_time = time.time()
    else:
        red_music_playing = False
        red_start_time = None

    for pid, box in matched.items():
        x1, y1, x2, y2 = box
        roi = gray[y1:y2, x1:x2]
        if roi is None or roi.size == 0:
            continue
        roi = cv2.resize(roi, ROI_SIZE)
        status = players.get(pid, {}).get("out", False)
        history = players.get(pid, {}).get("history", deque(maxlen=HISTORY_LEN))

        if len(history) == 0:
            for _ in range(HISTORY_LEN):
                history.append(roi.copy())

        avg_prev = np.mean(np.array(list(history)), axis=0).astype(np.uint8)

        if (
            state == "RED"
            and not status
            and red_start_time is not None
            and time.time() - red_start_time > RED_BUFFER_TIME
        ):
            diff = cv2.absdiff(avg_prev, roi)
            _, binar = cv2.threshold(diff, MOTION_BIN_TH, 255, cv2.THRESH_BINARY)
            motion_pixels = int(np.count_nonzero(binar))

            cv2.putText(
                frame_disp,
                f"M{pid}:{motion_pixels}",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

            if motion_pixels > MOTION_THRESHOLD:
                status = True
                print(f"🚫 Player {pid} moved! ({motion_pixels})")
                play_alert(pid)

                if pid not in moved_players:
                    moved_players.append(pid)

                threading.Thread(
                    target=handle_multiple_outs, args=([moved_players.copy()]), daemon=True
                ).start()
                moved_players.clear()

        if state == "GREEN":
            history.append(roi.copy())

        current_players[pid] = {
            "box": box,
            "history": history,
            "out": status,
            "last_seen": timestamp,
        }

        color = (0, 255, 0) if not status else (0, 0, 255)
        cv2.rectangle(frame_disp, (x1, y1), (x2, y2), color, 2)
        label = f"P{pid} {'OUT' if status else 'IN'}"
        cv2.putText(
            frame_disp, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    players = current_players

    # Indicator
    color = (0, 255, 0) if state == "GREEN" else (0, 0, 255)
    cv2.circle(frame_disp, (70, 70), 40, color, -1)
    cv2.putText(frame_disp, state, (130, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    cv2.imshow("🕹️ Red Light Green Light", frame_disp)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("t"):
        state = "RED" if state == "GREEN" else "GREEN"
        print(f"🔁 Light switched manually to {state}")
        serial_thread.send("T")

        # if state == "GREEN":tt
        #     serial_thread.send("0")
        # else:
        #     serial_thread.send("180")

    elif key == ord("r"):
        for pid in players:
            players[pid]["out"] = False
        serial_thread.send("0")
        print("♻️ All players reset to IN and servo reset to 0°")

    elif key == ord("q"):
        print("👋 Exiting game.")
        break

serial_thread.close()
cap.release()
cv2.destroyAllWindows()
print("🏁 Game Over.")

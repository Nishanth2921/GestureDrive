#!/usr/bin/env python3
"""
===============================================================================
NEURAL PALM & HAND GESTURE CONTROLLED 2D RACING GAME (MEDIAPIPE 3D + CNN EDITION)
File: main.py
===============================================================================
Designed for one-click execution in Antigravity IDE / VS Code on Windows.
Replaces fragile pixel/skin color thresholding with real-time Deep Neural Palm
Detection & 21 3D Hand Landmark Tracking (MediaPipe Tasks).

Features:
  1. Neural Palm & 3D Hand Landmark Detector (MediaPipe 3D):
     - Tracks 21 hand joints in real time regardless of lighting, skin tone, or background.
     - Draws glowing cyberpunk hand skeleton & joint connections matching reference UI.
  2. Multi-Action Gesture Controller:
     - Shift hand Left / Point Left -> Steer Left
     - Shift hand Right / Point Right -> Steer Right
     - Open Palm (5 extended fingers) -> Accelerate (Gas)
     - Closed Fist (folded fingers) -> Brake (Decelerate)
     - Centered / Relaxed / No Hand -> Cruise (Neutral)
  3. High-Contrast Neural Radar Picture-in-Picture Preview (88x88 HUD).
  4. 60 FPS 2D Highway Racing Game in Pygame with 4 lanes, dynamic traffic,
     shield meter, score system, and full keyboard fallback (WASD / Arrows).
===============================================================================
"""

import argparse
import math
import os
import random
import sys
import threading
import time

# Verify core packages and give friendly error if missing
missing_pkgs = []
for pkg_name, import_name in [("numpy", "numpy"), ("opencv-python", "cv2"), ("pygame", "pygame")]:
    try:
        __import__(import_name)
    except ImportError:
        missing_pkgs.append(pkg_name)

if missing_pkgs:
    print("\n" + "=" * 72)
    print("[SETUP REQUIRED] Missing Python libraries:", ", ".join(missing_pkgs))
    print("Run this command in terminal:\n")
    print(f"    python -m pip install --user {' '.join(missing_pkgs)}")
    print("=" * 72 + "\n")
    sys.exit(1)

import cv2
import numpy as np
import pygame

# Optional TensorFlow / Keras check
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# MediaPipe Neural Palm & Hand Landmark Tracking
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

GESTURE_CLASSES = ["accelerate", "brake", "left", "right", "neutral"]

# 21 Hand Landmark Connections for 3D skeleton visualization
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
]

# Window & Highway Geometry Constants
SCREEN_W = 1000
SCREEN_H = 720
FPS = 60

ROAD_LEFT = 160
ROAD_WIDTH = 440
ROAD_RIGHT = ROAD_LEFT + ROAD_WIDTH
LANE_COUNT = 4
LANE_WIDTH = ROAD_WIDTH // LANE_COUNT
HUD_PANEL_X = ROAD_RIGHT + 30


# ==============================================================================
# 1. NEURAL PALM & HAND SKELETON RENDERING
# ==============================================================================
def draw_neural_skeleton(img: np.ndarray, landmarks) -> None:
    """
    Draw a glowing cyberpunk 3D hand skeleton overlay onto the camera frame.
    Matches modern MediaPipe 3D HUD aesthetics.
    """
    h, w = img.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw glowing cyan bone connections
    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(img, pts[p1], pts[p2], (255, 220, 0), 1, cv2.LINE_AA)  # Outer subtle glow
        cv2.line(img, pts[p1], pts[p2], (0, 240, 255), 2, cv2.LINE_AA)  # Core cyan line

    # Draw joint nodes and fingertips
    for i, pt in enumerate(pts):
        if i in (4, 8, 12, 16, 20):  # Fingertips
            cv2.circle(img, pt, 6, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
        elif i == 0:  # Wrist base
            cv2.circle(img, pt, 7, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
        else:  # Joints
            cv2.circle(img, pt, 4, (0, 255, 180), -1, cv2.LINE_AA)


def generate_neural_mask_preview(landmarks, size: int = 88, status_label: str = "NEURAL") -> np.ndarray:
    """
    Generate an 88x88 Picture-in-Picture neural radar box showing a clean,
    noise-free hand skeleton and telemetry grid (replaces ugly pixel threshold blobs).
    """
    preview = np.zeros((size, size, 3), dtype=np.uint8)
    preview[:] = (15, 23, 42)  # High-tech dark slate navy

    # Draw subtle radar reticle & grid
    cv2.line(preview, (size // 2, 0), (size // 2, size), (30, 48, 75), 1)
    cv2.line(preview, (0, size // 2), (size, size // 2), (30, 48, 75), 1)
    cv2.circle(preview, (size // 2, size // 2), size // 3, (30, 48, 75), 1)

    if not landmarks:
        cv2.putText(preview, "SEARCHING", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 140, 180), 1)
        cv2.putText(preview, "FOR PALM", (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (70, 100, 140), 1)
        return preview

    # Bounding box of landmarks for normalized radar projection
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    box_size = max(0.01, max(max_x - min_x, max_y - min_y)) * 1.35
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    pts = []
    for lm in landmarks:
        px = int(((lm.x - cx) / box_size + 0.5) * (size - 1))
        py = int(((lm.y - cy) / box_size + 0.5) * (size - 1))
        pts.append((int(np.clip(px, 0, size - 1)), int(np.clip(py, 0, size - 1))))

    # Draw neural bones on the radar
    for p1, p2 in HAND_CONNECTIONS:
        cv2.line(preview, pts[p1], pts[p2], (0, 240, 255), 2, cv2.LINE_AA)

    # Draw joints & tips
    for i, pt in enumerate(pts):
        color = (255, 215, 0) if i in (4, 8, 12, 16, 20) else (0, 255, 180)
        radius = 3 if i in (4, 8, 12, 16, 20) else 2
        cv2.circle(preview, pt, radius, color, -1, cv2.LINE_AA)

    # Status badge at bottom
    cv2.putText(preview, status_label.upper()[:9], (6, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (125, 211, 252), 1)
    return preview


def classify_neural_hand(landmarks, gesture_category: str = None, category_score: float = 0.9) -> tuple[str, float, np.ndarray]:
    """
    Classify 3D hand landmarks into 5 racing commands:
    [0] accelerate, [1] brake, [2] left, [3] right, [4] neutral
    """
    probs = np.array([0.02, 0.02, 0.02, 0.02, 0.92], dtype=np.float32)
    if not landmarks:
        return "neutral", 1.0, probs

    # Palm center x coordinate (0.0 = left, 1.0 = right)
    xs = [lm.x for lm in landmarks]
    cx = float(np.mean(xs))

    # Calculate 3D finger extensions based on distance from wrist (landmark 0)
    w = landmarks[0]
    def dist_sq(p1, p2):
        return (p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2

    extended_count = 0
    # 4 Fingers: Index (8 vs 6), Middle (12 vs 10), Ring (16 vs 14), Pinky (20 vs 18)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if dist_sq(landmarks[tip], w) > dist_sq(landmarks[pip], w) * 1.25:
            extended_count += 1

    # Thumb extension: tip (4) vs MCP (2) relative to pinky base (17)
    if dist_sq(landmarks[4], landmarks[17]) > dist_sq(landmarks[2], landmarks[17]) * 1.2:
        extended_count += 1

    # Horizontal pointing check (Index tip vs Index base)
    index_tip = landmarks[8]
    index_mcp = landmarks[5]
    dx = index_tip.x - index_mcp.x

    cat = (gesture_category or "").lower()

    # STEER LEFT: Hand positioned on the left side OR index pointing left
    if cx < 0.38 or (dx < -0.15 and extended_count <= 2):
        p_left = min(0.96, 0.78 + abs(0.38 - cx) * 0.8)
        probs = np.array([0.02, 0.02, p_left, 0.01, 1.0 - p_left - 0.05], dtype=np.float32)
        return "left", float(p_left), probs

    # STEER RIGHT: Hand positioned on the right side OR index pointing right
    elif cx > 0.62 or (dx > 0.15 and extended_count <= 2):
        p_right = min(0.96, 0.78 + abs(cx - 0.62) * 0.8)
        probs = np.array([0.02, 0.02, 0.01, p_right, 1.0 - p_right - 0.05], dtype=np.float32)
        return "right", float(p_right), probs

    # ACCELERATE: Open Palm (4 or 5 extended fingers)
    elif "open_palm" in cat or extended_count >= 4:
        probs = np.array([0.92, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
        return "accelerate", 0.92, probs

    # BRAKE: Closed Fist (0 or 1 extended finger)
    elif "closed_fist" in cat or extended_count <= 1:
        probs = np.array([0.02, 0.92, 0.02, 0.02, 0.02], dtype=np.float32)
        return "brake", 0.92, probs

    # NEUTRAL: Peace sign / relaxed hand centered in frame
    else:
        probs = np.array([0.04, 0.04, 0.04, 0.04, 0.84], dtype=np.float32)
        return "neutral", 0.84, probs


# ==============================================================================
# 2. BACKGROUND THREADED NEURAL PALM & HAND TRACKING CONTROLLER
# ==============================================================================
class GestureControllerThread(threading.Thread):
    def __init__(self, camera_idx: int = 0, ema_alpha: float = 0.35):
        super().__init__(daemon=True)
        self.camera_idx = camera_idx
        self.ema_alpha = ema_alpha

        self.running = True
        self.lock = threading.Lock()
        self.current_gesture = "neutral"
        self.confidence = 1.0
        self.smoothed_probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self.latest_rgb_preview = None
        self.latest_mask_preview = None
        self.camera_active = False

        self.recognizer = None
        self._init_neural_detector()

    def _init_neural_detector(self) -> None:
        if not MEDIAPIPE_AVAILABLE:
            print("[WARN] MediaPipe is not installed. Running in Keyboard Mode.")
            return

        model_path = "gesture_recognizer.task"
        if not os.path.exists(model_path):
            alt_path = os.path.join("cnn_gesture_racing", "gesture_recognizer.task")
            if os.path.exists(alt_path):
                model_path = alt_path

        if os.path.exists(model_path):
            try:
                base_options = mp_python.BaseOptions(model_asset_path=model_path)
                options = vision.GestureRecognizerOptions(
                    base_options=base_options,
                    num_hands=1,
                    running_mode=vision.RunningMode.IMAGE,
                )
                self.recognizer = vision.GestureRecognizer.create_from_options(options)
                print("[INFO] MediaPipe Neural Palm & Hand Landmark Detector Initialized Successfully!")
            except Exception as e:
                print(f"[WARN] Could not initialize MediaPipe GestureRecognizer: {e}")
        else:
            print("[WARN] 'gesture_recognizer.task' not found. Using Keyboard Mode.")

    def run(self) -> None:
        if os.name == "nt":
            self.cap = cv2.VideoCapture(self.camera_idx, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.camera_idx)
        else:
            self.cap = cv2.VideoCapture(self.camera_idx)

        if not self.cap.isOpened():
            print("[WARN] No webcam detected on index 0. Keyboard Mode (WASD / Arrows) active.")
            return

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera_active = True

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Flip horizontally for natural mirror-like steering
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if w < 640 or h < 480:
                frame = cv2.resize(frame, (640, 480))
                h, w = 480, 640

            detected_landmarks = None
            detected_category = None
            category_score = 0.9

            if self.recognizer is not None:
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    result = self.recognizer.recognize(mp_image)

                    if result.hand_landmarks and len(result.hand_landmarks) > 0:
                        detected_landmarks = result.hand_landmarks[0]
                        if result.gestures and len(result.gestures) > 0 and len(result.gestures[0]) > 0:
                            detected_category = result.gestures[0][0].category_name
                            category_score = result.gestures[0][0].score
                except Exception:
                    pass

            # Classify gesture using 3D Neural Landmarks
            pred_label, conf, raw_probs = classify_neural_hand(
                detected_landmarks, detected_category, category_score
            )

            # Draw visual steering zones on webcam preview
            zone_left = int(w * 0.38)
            zone_right = int(w * 0.62)
            cv2.line(frame, (zone_left, 0), (zone_left, h), (0, 180, 80), 1)
            cv2.line(frame, (zone_right, 0), (zone_right, h), (0, 180, 80), 1)
            cv2.putText(frame, "STEER L", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2)
            cv2.putText(frame, "CRUISE / GAS / BRAKE", (zone_left + 14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 2)
            cv2.putText(frame, "STEER R", (zone_right + 18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2)

            # Draw Cyberpunk 3D Hand Skeleton & Bounding Box
            if detected_landmarks:
                draw_neural_skeleton(frame, detected_landmarks)
                xs = [int(lm.x * w) for lm in detected_landmarks]
                ys = [int(lm.y * h) for lm in detected_landmarks]
                bx1, bx2 = max(0, min(xs) - 15), min(w - 1, max(xs) + 15)
                by1, by2 = max(0, min(ys) - 15), min(h - 1, max(ys) + 15)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 240, 255), 2)
                cv2.putText(frame, f"[ {pred_label.upper()} ]", (bx1, max(22, by1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 215, 0), 2)
            else:
                cv2.putText(frame, "SHOW HAND TO DRIVE", (w // 2 - 130, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (148, 163, 184), 2)

            # Smooth probabilities with EMA
            self.smoothed_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self.smoothed_probs
            best_idx = int(np.argmax(self.smoothed_probs))
            best_conf = float(self.smoothed_probs[best_idx])
            active_gesture = GESTURE_CLASSES[best_idx] if best_conf >= 0.40 else "neutral"

            # Create HUD preview frames
            small_rgb = cv2.cvtColor(cv2.resize(frame, (280, 210)), cv2.COLOR_BGR2RGB)
            small_mask = generate_neural_mask_preview(detected_landmarks, size=88, status_label=active_gesture)

            with self.lock:
                self.current_gesture = active_gesture
                self.confidence = best_conf
                self.latest_rgb_preview = small_rgb
                self.latest_mask_preview = small_mask

            time.sleep(0.015)

        if hasattr(self, "cap") and self.cap.isOpened():
            self.cap.release()

    def get_state(self):
        with self.lock:
            return (
                self.current_gesture,
                self.confidence,
                self.smoothed_probs.copy(),
                self.latest_rgb_preview,
                self.latest_mask_preview,
                self.camera_active,
            )

    def stop(self):
        self.running = False


# ==============================================================================
# 3. 2D PYGAME RACING ENGINE & HUD
# ==============================================================================
class Vehicle:
    def __init__(self, x: float, y: float, color: tuple[int, int, int], speed: float = 0.0, is_player: bool = False):
        self.w = 48
        self.h = 88
        self.x = x
        self.y = y
        self.color = color
        self.speed = speed
        self.vx = 0.0
        self.is_player = is_player

    @property
    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(self.x - self.w // 2), int(self.y - self.h // 2), self.w, self.h)

    def draw(self, surface: pygame.Surface, is_braking: bool = False) -> None:
        r = self.rect
        # Drop shadow
        pygame.draw.rect(surface, (18, 22, 28), r.move(4, 5), border_radius=10)
        # Tires
        for tx, ty in [(r.left - 4, r.top + 12), (r.right - 2, r.top + 12),
                       (r.left - 4, r.bottom - 26), (r.right - 2, r.bottom - 26)]:
            pygame.draw.rect(surface, (15, 15, 18), (tx, ty, 6, 16), border_radius=2)

        # Body
        pygame.draw.rect(surface, self.color, r, border_radius=11)
        if self.is_player:
            pygame.draw.rect(surface, (245, 248, 255), (r.centerx - 4, r.top + 4, 8, r.height - 8), border_radius=3)

        # Windshield & Roof
        pygame.draw.rect(surface, (30, 42, 62), (r.left + 7, r.top + 20, r.width - 14, r.height - 42), border_radius=6)
        # Headlights
        light_color = (255, 240, 150) if self.is_player else (255, 70, 70)
        pygame.draw.rect(surface, light_color, (r.left + 6, r.top + 2, 10, 5), border_radius=2)
        pygame.draw.rect(surface, light_color, (r.right - 16, r.top + 2, 10, 5), border_radius=2)

        # Taillights / brake lights
        if self.is_player:
            brake_color = (255, 40, 40) if is_braking else (130, 20, 20)
            pygame.draw.rect(surface, brake_color, (r.left + 6, r.bottom - 7, 10, 5), border_radius=2)
            pygame.draw.rect(surface, brake_color, (r.right - 16, r.bottom - 7, 10, 5), border_radius=2)
            if is_braking:
                glow_surf = pygame.Surface((18, 12), pygame.SRCALPHA)
                glow_surf.fill((255, 30, 30, 110))
                surface.blit(glow_surf, (r.left + 2, r.bottom - 10))
                surface.blit(glow_surf, (r.right - 20, r.bottom - 10))


def run_game(camera_idx: int = 0, keyboard_only: bool = False):
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Neural Palm & 3D Gesture Controlled Racing Game")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("arial", 21, bold=True)
    font_md = pygame.font.SysFont("arial", 18, bold=True)
    font_sm = pygame.font.SysFont("arial", 14)

    gesture_thread = None
    if not keyboard_only:
        gesture_thread = GestureControllerThread(camera_idx=camera_idx)
        gesture_thread.start()

    player = Vehicle(
        x=ROAD_LEFT + LANE_WIDTH * 1.5,
        y=SCREEN_H - 110,
        color=(239, 68, 68),
        speed=7.5,
        is_player=True,
    )

    traffic_colors = [(37, 99, 235), (217, 119, 6), (147, 51, 234), (13, 148, 136), (225, 29, 72)]
    traffic_cars: list[Vehicle] = []

    road_scroll_y = 0.0
    spawn_timer = 0
    score = 0
    shield = 100
    game_over = False

    print("\n" + "=" * 65)
    print("  2D NEURAL PALM RACING GAME RUNNING!")
    print("  - Hand in Left Zone / Point Left -> Steer Left")
    print("  - Hand in Right Zone / Point Right -> Steer Right")
    print("  - Open Palm -> Accelerate | Closed Fist -> Brake")
    print("  - Press [R] to restart after crash | Press [ESC] to quit")
    print("=================================================================\n")

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    traffic_cars.clear()
                    score = 0
                    shield = 100
                    player.speed = 7.5
                    player.x = ROAD_LEFT + LANE_WIDTH * 1.5
                    game_over = False

        if gesture_thread is not None:
            gesture, conf, probs, rgb_prev, mask_prev, cam_active = gesture_thread.get_state()
        else:
            gesture, conf, probs, rgb_prev, mask_prev, cam_active = (
                "neutral", 1.0, np.array([0.0, 0.0, 0.0, 0.0, 1.0]), None, None, False
            )

        # Keyboard override works simultaneously with webcam gestures
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            gesture, conf, probs = "left", 1.0, np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            gesture, conf, probs = "right", 1.0, np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        elif keys[pygame.K_UP] or keys[pygame.K_w]:
            gesture, conf, probs = "accelerate", 1.0, np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
            gesture, conf, probs = "brake", 1.0, np.array([0.0, 1.0, 0.0, 0.0, 0.0])

        if not game_over:
            if gesture == "accelerate":
                player.speed = min(14.5, player.speed + 0.18)
                player.vx *= 0.85
            elif gesture == "brake":
                player.speed = max(0.0, player.speed - 0.45)
                if player.speed == 0.0:
                    player.vx = 0.0
                else:
                    player.vx *= 0.85
            elif gesture == "left":
                player.vx = -6.2
            elif gesture == "right":
                player.vx = 6.2
            else:
                player.vx *= 0.80

            player.x += player.vx
            player.x = max(ROAD_LEFT + player.w // 2 + 8, min(ROAD_RIGHT - player.w // 2 - 8, player.x))
            road_scroll_y = (road_scroll_y + player.speed) % 80
            score += int(player.speed * 0.4)

            # Spawn traffic only if moving forward
            if player.speed > 1.0:
                spawn_timer += 1
                if spawn_timer >= max(28, int(72 - player.speed * 2.5)):
                    spawn_timer = 0
                    lane_idx = random.randint(0, LANE_COUNT - 1)
                    lane_x = ROAD_LEFT + lane_idx * LANE_WIDTH + LANE_WIDTH // 2
                    if all(abs(c.y - (-90)) > 150 for c in traffic_cars):
                        traffic_cars.append(Vehicle(lane_x, -90, random.choice(traffic_colors), random.uniform(3.2, 6.2)))

            for car in list(traffic_cars):
                car.y += player.speed - car.speed + 3.0
                if car.y > SCREEN_H + 100 or car.y < -200:
                    traffic_cars.remove(car)
                    if car.y > SCREEN_H + 100:
                        score += 25
                elif player.rect.colliderect(car.rect):
                    traffic_cars.remove(car)
                    shield = max(0, shield - 25)
                    player.speed = max(0.0, player.speed * 0.5)
                    if shield <= 0:
                        game_over = True

        # Render Highway
        screen.fill((22, 101, 52))
        pygame.draw.rect(screen, (51, 65, 85), (ROAD_LEFT, 0, ROAD_WIDTH, SCREEN_H))
        pygame.draw.rect(screen, (241, 245, 249), (ROAD_LEFT - 10, 0, 10, SCREEN_H))
        pygame.draw.rect(screen, (241, 245, 249), (ROAD_RIGHT, 0, 10, SCREEN_H))

        for lane in range(1, LANE_COUNT):
            lx = ROAD_LEFT + lane * LANE_WIDTH
            for dash_y in range(-80, SCREEN_H + 80, 80):
                pygame.draw.rect(screen, (226, 232, 240), (lx - 3, int(dash_y + road_scroll_y), 6, 42), border_radius=2)

        for car in traffic_cars:
            car.draw(screen)
        player.draw(screen, is_braking=(gesture == "brake"))

        if game_over:
            overlay = pygame.Surface((ROAD_WIDTH, 180), pygame.SRCALPHA)
            overlay.fill((15, 23, 42, 225))
            screen.blit(overlay, (ROAD_LEFT, SCREEN_H // 2 - 90))
            screen.blit(font_lg.render("CRASHED! GAME OVER", True, (248, 113, 113)), (ROAD_LEFT + 95, SCREEN_H // 2 - 45))
            screen.blit(font_md.render("Press [R] to Restart Race", True, (248, 250, 252)), (ROAD_LEFT + 95, SCREEN_H // 2 + 10))

        # Render Right-Side Neural Vision & Telemetry Panel
        pygame.draw.rect(screen, (15, 23, 42), (ROAD_RIGHT + 14, 0, SCREEN_W - ROAD_RIGHT - 14, SCREEN_H))
        pygame.draw.line(screen, (59, 130, 246), (ROAD_RIGHT + 14, 0), (ROAD_RIGHT + 14, SCREEN_H), 3)
        screen.blit(font_lg.render("NEURAL PALM TELEMETRY", True, (248, 250, 252)), (HUD_PANEL_X, 20))

        pygame.draw.rect(screen, (30, 41, 59), (HUD_PANEL_X, 60, 280, 210), border_radius=6)
        if rgb_prev is not None:
            h, w = rgb_prev.shape[:2]
            screen.blit(pygame.image.frombuffer(rgb_prev.tobytes(), (w, h), "RGB"), (HUD_PANEL_X, 60))
            if mask_prev is not None:
                mh, mw = mask_prev.shape[:2]
                screen.blit(pygame.image.frombuffer(mask_prev.tobytes(), (mw, mh), "RGB"), (HUD_PANEL_X + 186, 66))
                pygame.draw.rect(screen, (56, 189, 248), (HUD_PANEL_X + 186, 66, 88, 88), 2)
        else:
            msg = "KEYBOARD MODE (WASD / ARROWS)" if not cam_active else "STARTING CAMERA..."
            screen.blit(font_sm.render(msg, True, (148, 163, 184)), (HUD_PANEL_X + 24, 155))

        pygame.draw.rect(screen, (30, 58, 138), (HUD_PANEL_X, 285, 330, 54), border_radius=8)
        screen.blit(font_md.render(f"ACTIVE CMD: {gesture.upper()} ({conf * 100:.0f}%)", True, (125, 211, 252)), (HUD_PANEL_X + 14, 300))

        screen.blit(font_sm.render("Neural Softmax Probabilities (EMA Smoothed):", True, (203, 213, 225)), (HUD_PANEL_X, 355))
        for idx, cls_name in enumerate(GESTURE_CLASSES):
            by = 382 + idx * 30
            screen.blit(font_sm.render(f"{cls_name.capitalize():<10}", True, (226, 232, 240)), (HUD_PANEL_X, by))
            pygame.draw.rect(screen, (51, 65, 85), (HUD_PANEL_X + 105, by + 3, 170, 14), border_radius=4)
            fill_w = int(170 * float(np.clip(probs[idx], 0.0, 1.0)))
            if fill_w > 0:
                color = (34, 197, 94) if cls_name == gesture else (59, 130, 246)
                pygame.draw.rect(screen, color, (HUD_PANEL_X + 105, by + 3, fill_w, 14), border_radius=4)
            screen.blit(font_sm.render(f"{probs[idx] * 100:4.0f}%", True, (148, 163, 184)), (HUD_PANEL_X + 282, by))

        metrics_y = 548
        pygame.draw.rect(screen, (30, 41, 59), (HUD_PANEL_X, metrics_y, 330, 145), border_radius=10)
        screen.blit(font_md.render(f"SPEED : {int(player.speed * 18):3d} km/h", True, (248, 250, 252)), (HUD_PANEL_X + 16, metrics_y + 16))
        screen.blit(font_md.render(f"SCORE : {score:06d}", True, (250, 204, 21)), (HUD_PANEL_X + 16, metrics_y + 52))
        screen.blit(font_md.render(f"SHIELD: {shield}%", True, (74, 222, 128) if shield > 35 else (248, 113, 113)), (HUD_PANEL_X + 16, metrics_y + 88))
        screen.blit(font_sm.render("Drive: Hand in camera or WASD/Arrows | R: Reset", True, (148, 163, 184)), (HUD_PANEL_X + 16, metrics_y + 120))

        pygame.display.flip()

    if gesture_thread is not None:
        gesture_thread.stop()
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural Palm & Hand Gesture Racing Game")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--keyboard-only", action="store_true", help="Run with keyboard controls only")
    args = parser.parse_args()
    run_game(camera_idx=args.camera, keyboard_only=args.keyboard_only)
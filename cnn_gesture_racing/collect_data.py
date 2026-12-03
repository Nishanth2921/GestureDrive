#!/usr/bin/env python3
"""
Module 1: Hand Gesture Dataset Collector (collect_data.py)
----------------------------------------------------------
Captures real-time webcam images inside a Region of Interest (ROI), applies
adaptive skin-color & Otsu thresholding segmentation, resizes to 64x64, and
organizes images into train/ and val/ splits across 5 racing gesture classes:
  0: accelerate (Open Palm)
  1: brake      (Closed Fist)
  2: left       (Thumb / Index Pointing Left)
  3: right      (Thumb / Index Pointing Right)
  4: neutral    (Two Fingers / Relaxed / Empty ROI)

Usage:
  python collect_data.py --samples 300 --img-size 64
"""

import argparse
import os
import time
import cv2
import numpy as np

GESTURE_CLASSES = ["accelerate", "brake", "left", "right", "neutral"]

GESTURE_DESCRIPTIONS = {
    "accelerate": "Open Palm (All 5 fingers up) -> Speed Up",
    "brake": "Closed Fist (0 fingers up) -> Brake / Slow Down",
    "left": "Point Left (Thumb/Index left) -> Steer Left",
    "right": "Point Right (Thumb/Index right) -> Steer Right",
    "neutral": "Peace Sign or Empty Box -> Cruise Straight",
}


def setup_directories(base_dir: str, classes: list[str]) -> None:
    """Create train and validation directories for all gesture classes."""
    for split in ["train", "val"]:
        for cls_name in classes:
            path = os.path.join(base_dir, split, cls_name)
            os.makedirs(path, exist_ok=True)


def preprocess_roi(roi_bgr: np.ndarray, img_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert BGR Region of Interest (ROI) into a clean, normalized 64x64 binary
    hand mask suitable for CNN training and inference.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        empty = np.zeros((img_size, img_size), dtype=np.uint8)
        return empty, empty

    # 1. YCrCb Skin Filter
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    lower_skin_y = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin_y = np.array([255, 173, 127], dtype=np.uint8)
    mask_y = cv2.inRange(ycrcb, lower_skin_y, upper_skin_y)

    # 2. HSV Skin Filter for robustness against lighting variations
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lower_skin_h = np.array([0, 28, 50], dtype=np.uint8)
    upper_skin_h = np.array([25, 255, 255], dtype=np.uint8)
    mask_h = cv2.inRange(hsv, lower_skin_h, upper_skin_h)

    # Intersection of skin color filters
    skin = cv2.bitwise_and(mask_y, mask_h)

    # Use skin mask if detected, otherwise fall back to mask_y or contrast threshold
    if np.count_nonzero(skin) > 0.01 * skin.size:
        combined = skin
    elif np.count_nonzero(mask_y) > 0.01 * mask_y.size:
        combined = mask_y
    else:
        # Grayscale Otsu fallback with safety inversion check (prevents all-white background)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.count_nonzero(otsu) > 0.60 * otsu.size:
            otsu = cv2.bitwise_not(otsu)
        combined = otsu

    # Morphological clean up to remove noise specks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Resize to target CNN input dimension (e.g., 64x64)
    resized = cv2.resize(cleaned, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return cleaned, resized


def main():
    parser = argparse.ArgumentParser(description="Collect Hand Gesture Dataset for CNN Racing Game")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Output dataset directory")
    parser.add_argument("--samples", type=int, default=300, help="Samples per gesture class")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio (default 0.2)")
    parser.add_argument("--img-size", type=int, default=64, help="CNN input image dimension (default 64)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default 0)")
    args = parser.parse_args()

    setup_directories(args.data_dir, GESTURE_CLASSES)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check camera index or permissions.")
        return

    # ROI coordinates on 640x480 frame (top-right box)
    roi_x1, roi_y1, roi_x2, roi_y2 = 340, 60, 610, 330

    current_class_idx = 0
    capturing = False
    captured_count = 0

    print("=================================================================")
    print("  CNN GESTURE RACING GAME - DATASET COLLECTION UTILITY")
    print("=================================================================")
    print("Controls:")
    print("  [SPACE] : Start / Pause capturing for current gesture class")
    print("  [N]     : Advance to next gesture class")
    print("  [Q/ESC] : Quit collector")
    print("-----------------------------------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror frame for natural interaction
        cls_name = GESTURE_CLASSES[current_class_idx]

        # Extract and preprocess ROI
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        mask_display, cnn_input = preprocess_roi(roi, args.img_size)

        # Save image if capturing is active
        if capturing and captured_count < args.samples:
            is_val = (captured_count % int(1.0 / args.val_split) == 0) if args.val_split > 0 else False
            split_folder = "val" if is_val else "train"
            filename = f"{cls_name}_{int(time.time() * 1000)}_{captured_count:04d}.png"
            save_path = os.path.join(args.data_dir, split_folder, cls_name, filename)
            cv2.imwrite(save_path, cnn_input)
            captured_count += 1
            time.sleep(0.03)  # ~30 samples/sec

            if captured_count >= args.samples:
                capturing = False
                print(f"[INFO] Completed {args.samples} samples for '{cls_name}'. Press [N] for next class.")

        # Draw ROI box and UI overlay
        box_color = (0, 255, 0) if capturing else (0, 200, 255)
        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), box_color, 2)

        cv2.rectangle(frame, (0, 0), (640, 52), (20, 25, 38), -1)
        cv2.putText(
            frame,
            f"Class [{current_class_idx + 1}/{len(GESTURE_CLASSES)}]: {cls_name.upper()} ({captured_count}/{args.samples})",
            (15, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            GESTURE_DESCRIPTIONS[cls_name],
            (15, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (140, 220, 255),
            1,
        )

        status_text = "STATUS: RECORDING..." if capturing else "STATUS: PAUSED (Press SPACE to record, N for next)"
        cv2.putText(
            frame,
            status_text,
            (15, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 120) if capturing else (200, 200, 200),
            2,
        )

        cv2.imshow("Gesture Collector - Live Frame", frame)
        cv2.imshow("Preprocessed ROI Mask (64x64 Upscaled)", cv2.resize(cnn_input, (220, 220)))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            capturing = not capturing
        elif key == ord("n"):
            capturing = False
            captured_count = 0
            current_class_idx = (current_class_idx + 1) % len(GESTURE_CLASSES)
            print(f"[INFO] Switched to class: {GESTURE_CLASSES[current_class_idx]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

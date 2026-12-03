# GestureDrive 2D

GestureDrive 2D is a Python arcade racing game controlled by hand gestures detected through a webcam. It uses MediaPipe hand landmarks, OpenCV, and Pygame, with keyboard controls available as an alternative.

## Features

- Accelerate, brake, steer, or cruise using webcam-detected hand gestures.
- Race through a four-lane highway with traffic, collision handling, a shield meter, and score tracking.
- View the camera feed, hand tracking, gesture confidence, and driving telemetry in the game HUD.
- Play without a webcam in keyboard-only mode.
- Explore optional scripts for collecting gesture images and training a CNN model in [`cnn_gesture_racing/`](./cnn_gesture_racing/).

The main game uses MediaPipe's Gesture Recognizer task model. The CNN scripts are a separate experimental pipeline and are not required to play the main game.

## Requirements

- Python 3.10–3.12
- `pip`
- Windows, macOS, or Linux
- A webcam for gesture controls (optional for keyboard-only play)

## Installation

From the project directory, create and activate a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the game dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For webcam gesture controls, download the Gesture Recognizer task model from the [MediaPipe guide](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer) and save it as `gesture_recognizer.task` in the project root. The model file is not included. Keyboard-only mode does not require the model or a webcam.

## Usage

Start the game with the default webcam:

```bash
python main.py
```

Select a different webcam by device index:

```bash
python main.py --camera 1
```

Play using keyboard controls only:

```bash
python main.py --keyboard-only
```

Controls: **W / Up** accelerate, **S / Down** brake, **A / Left** steer left, **D / Right** steer right, and **R** restart after a crash.

## Optional CNN tools

The `cnn_gesture_racing/` directory contains a webcam data collector and a TensorFlow/Keras training pipeline. Install its additional dependencies:

```bash
python -m pip install -r cnn_gesture_racing/requirements.txt
```

Collect webcam samples for the gesture classes:

```bash
python cnn_gesture_racing/collect_data.py --data-dir dataset --samples 300
```

Train using collected data:

```bash
python cnn_gesture_racing/train_cnn.py --data-dir dataset --epochs 25
```

Or generate a synthetic dataset and train:

```bash
python cnn_gesture_racing/train_cnn.py --generate-synthetic --data-dir dataset --epochs 15
```

Collected images, model weights, generated class mappings, and downloaded task models are local files and are excluded from version control.

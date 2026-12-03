# Optional CNN Gesture Tools

This directory contains a webcam gesture dataset collector and a TensorFlow/Keras CNN training pipeline. The main game uses MediaPipe for live gesture recognition and does not load the CNN model produced by these tools.

Run the following commands from the repository root.

## Install

Install the additional dependencies:

```bash
python -m pip install -r cnn_gesture_racing/requirements.txt
```

## Collect a dataset

The collector saves gesture images under `dataset/`:

```bash
python cnn_gesture_racing/collect_data.py --data-dir dataset --samples 300 --img-size 64
```

Use **Space** to start or pause collection, **N** to advance through the five gesture classes, and **Q** or **Esc** to quit.

## Train the CNN

Train with the collected data:

```bash
python cnn_gesture_racing/train_cnn.py --data-dir dataset --epochs 25
```

To generate synthetic samples before training:

```bash
python cnn_gesture_racing/train_cnn.py --generate-synthetic --data-dir dataset --epochs 15
```

Training writes model weights and a class-index mapping to the current working directory. Generated model files, class mappings, and datasets are excluded from version control.

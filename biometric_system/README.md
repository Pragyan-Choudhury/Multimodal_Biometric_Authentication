# Multi-modal Recognition System

A desktop biometric application using face recognition and voice verification.

This folder contains the RealSense-enabled face + voice enrollment GUI and supporting modules for:

- face detection and embedding
- pose and image-quality filtering
- enroll/register faces
- record voice samples
- verify voice against enrolled face IDs
- RealSense depth + color capture via `pyrealsense2`

## Main entrypoint

The primary application in this folder is `main_depth_cam.py`, which uses an Intel RealSense camera to capture aligned color and depth frames.

### Run the app

```bash
cd /home/arc3/newfusion/biometric_system
python main_depth_cam.py
```

If your default Python is not the correct version, use `python3`.

## Features

- Real-time face detection on RGB frames
- Face-quality filtering (`face_is_usable`)
- Pose validation before enrollment
- Face embedding and enrollment using `FaceEmbedder`
- Voice recording through `voice.recorder.record_audio`
- Voice embedding and matching via `voice.embedding`
- GUI controls for:
  - Register Face
  - Add Voice
  - Verify Voice

## Requirements

The application depends on the packages listed in `requirements.txt` plus a few hardware-related libraries.

Install the Python requirements:

```bash
cd /home/arc3/newfusion/biometric_system
pip install -r requirements.txt
```

Additional packages you may need:

```bash
pip install opencv-python pyrealsense2 torch torchvision torchaudio
```

Notes:
- `pyrealsense2` is required for Intel RealSense cameras.
- `opencv-python` is required for `cv2`.
- `tkinter` is required for the GUI; it is typically included with standard Python distributions.

## Notes about variants

- `main_depth_cam.py`: RealSense-based version using `pyrealsense2`
- `main.py`: standard webcam version using `cv2.VideoCapture(0)`
- `main_depth_cam_v2.py`: alternate RealSense version

## Project structure

- `main_depth_cam.py`: RealSense biometric GUI application
- `main.py`: webcam-based biometric GUI application
- `main_depth_cam_v2.py`: second RealSense-based variant
- `face/`: face detector, embedder, pose, and quality utilities
- `voice/`: audio recording and embedding utilities
- `memory/`: face/voice enrollment and database logic
- `dataset/`, `captures/`: storage for enrolled data and samples

## Hardware

- Intel RealSense camera
- Microphone for voice enrollment and verification

## Troubleshooting

- If the app fails to open the camera, verify that the RealSense device is connected and accessible.
- If audio recording fails, check that your microphone is available and that `sounddevice` is configured correctly.
- If `pyrealsense2` installation fails, install the RealSense SDK for your OS before installing the Python package.

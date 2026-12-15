# MediaPipe Face & Object Recognition

Real-time face recognition and multi-object detection using **Google MediaPipe Tasks** (`FaceDetector` + `ObjectDetector`) and **OpenCV SFace** (`FaceRecognizerSF`). Zero TensorFlow or ONNX Runtime dependencies required (works natively on Python 3.12–3.15+).

## Project Structure

```text
mediapipe-face-recognition/
├── .gitignore
├── README.md
├── requirements.txt
├── setup.sh
├── recognize.py
├── models/
│   ├── blaze_face_short_range.tflite
│   ├── efficientdet_lite0.tflite
│   └── face_recognition_sface_2021dec.onnx
└── dataset/
    └── Violet/
        └── photo1.jpg
```

## Quick Start

1. **Install Python dependencies** (or use your existing environment with `mediapipe`, `opencv-contrib-python`, and `numpy`):
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the pre-trained models** into `models/`:
   ```bash
   bash setup.sh
   ```

3. **Add reference photos** to `dataset/<PersonName>/` (e.g., `dataset/Violet/me.jpg`). Any subfolder name inside `dataset/` becomes that person's recognition label.

4. **Run the webcam recognizer**:
   ```bash
   python recognize.py
   ```
   Press **`q`** while the camera window is focused to quit.

#!/usr/bin/env bash
set -e

mkdir -p models

echo "Downloading MediaPipe BlazeFace Short Range detector..."
wget -O models/blaze_face_short_range.tflite \
  https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

echo "Downloading MediaPipe EfficientDet-Lite0 object detector..."
wget -O models/efficientdet_lite0.tflite \
  https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite

echo "Downloading OpenCV SFace recognition model..."
wget -O models/face_recognition_sface_2021dec.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

echo "Setup complete! Add photos to dataset/<PersonName>/ and run: python recognize.py"

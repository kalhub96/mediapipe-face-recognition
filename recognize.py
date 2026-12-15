from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
FACE_DETECTOR_MODEL = BASE_DIR / "models" / "blaze_face_short_range.tflite"
OBJECT_DETECTOR_MODEL = BASE_DIR / "models" / "efficientdet_lite0.tflite"
RECOGNIZER_MODEL = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"
DATASET_DIR = BASE_DIR / "dataset"

FACE_CONFIDENCE = 0.6
OBJECT_CONFIDENCE = 0.5
COSINE_THRESHOLD = 0.363  # Official SFace threshold


def check_models():
    missing = [
        p.name for p in (FACE_DETECTOR_MODEL, OBJECT_DETECTOR_MODEL, RECOGNIZER_MODEL)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing model file(s) in {BASE_DIR / 'models'}: {', '.join(missing)}\n"
            "Run 'bash setup.sh' first to download the required models."
        )


def init_models():
    """Initializes MediaPipe FaceDetector, MediaPipe ObjectDetector, and OpenCV SFace."""
    face_opts = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL)),
        min_detection_confidence=FACE_CONFIDENCE,
    )
    face_detector = vision.FaceDetector.create_from_options(face_opts)

    obj_opts = vision.ObjectDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(OBJECT_DETECTOR_MODEL)),
        score_threshold=OBJECT_CONFIDENCE,
        max_results=10,
        category_denylist=["person"],  # Skip generic 'person' box since FaceDetector handles people
    )
    object_detector = vision.ObjectDetector.create_from_options(obj_opts)

    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
    return face_detector, object_detector, recognizer


def get_embedding(image_bgr, detection, recognizer):
    """Aligns a detected face using MediaPipe keypoints and extracts a 128-D SFace vector."""
    h, w, _ = image_bgr.shape
    bbox = detection.bounding_box
    kps = detection.keypoints

    face_box = np.array([
        bbox.origin_x, bbox.origin_y, bbox.width, bbox.height,
        kps[0].x * w, kps[0].y * h,
        kps[1].x * w, kps[1].y * h,
        kps[2].x * w, kps[2].y * h,
        kps[3].x * w, kps[3].y * h,
        kps[3].x * w, kps[3].y * h,
        detection.categories[0].score
    ], dtype=np.float32)

    aligned = recognizer.alignCrop(image_bgr, face_box)
    return recognizer.feature(aligned)


def load_dataset(face_detector, recognizer):
    """Reads dataset/<PersonName>/*.jpg and builds a normalized average face embedding per person."""
    known_faces = {}
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

    if not DATASET_DIR.exists():
        return known_faces

    for person_dir in sorted(DATASET_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        embeddings = []
        for img_path in person_dir.iterdir():
            if img_path.suffix.lower() not in valid_exts:
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            res = face_detector.detect(mp_img)
            if res.detections:
                embeddings.append(get_embedding(img, res.detections[0], recognizer))

        if embeddings:
            mean_emb = np.mean(embeddings, axis=0)
            mean_emb /= np.linalg.norm(mean_emb)
            known_faces[person_dir.name] = mean_emb
            print(f"[Enrolled] {person_dir.name} ({len(embeddings)} image(s))")

    return known_faces


def draw_labeled_box(frame, x1, y1, x2, y2, label, color):
    """Draws a bounding box square/rectangle with a solid background tag for readable text."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - text_h - 10)), (x1 + text_w + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    check_models()
    face_detector, object_detector, recognizer = init_models()
    known_faces = load_dataset(face_detector, recognizer)

    if not known_faces:
        print("Warning: No faces enrolled in dataset/. Add photos to dataset/<Name>/ for identity matching.")

    cap = cv2.VideoCapture(0)
    print("Running Face + Object Recognition... Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV) to RGB (MediaPipe) once and reuse for both detectors
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # --- 1. Detect & Draw Objects (Blue Boxes) ---
        obj_res = object_detector.detect(mp_img)
        for detection in obj_res.detections:
            bbox = detection.bounding_box
            category = detection.categories[0]
            x1, y1 = max(0, bbox.origin_x), max(0, bbox.origin_y)
            x2, y2 = x1 + bbox.width, y1 + bbox.height
            label = f"{category.category_name} ({category.score:.2f})"
            draw_labeled_box(frame, x1, y1, x2, y2, label, color=(255, 140, 0))  # Blue

        # --- 2. Detect, Recognize & Draw Faces (Green = Known, Red = Unknown) ---
        face_res = face_detector.detect(mp_img)
        for detection in face_res.detections:
            live_emb = get_embedding(frame, detection, recognizer)
            best_match = "Unknown"
            best_score = 0.0

            for name, ref_emb in known_faces.items():
                score = recognizer.match(ref_emb, live_emb, cv2.FaceRecognizerSF_FR_COSINE)
                if score > best_score:
                    best_score = score
                    if score >= COSINE_THRESHOLD:
                        best_match = name

            bbox = detection.bounding_box
            x1, y1 = max(0, bbox.origin_x), max(0, bbox.origin_y)
            x2, y2 = x1 + bbox.width, y1 + bbox.height
            color = (0, 200, 0) if best_match != "Unknown" else (0, 0, 220)
            label = f"{best_match} ({best_score:.2f})"
            draw_labeled_box(frame, x1, y1, x2, y2, label, color=color)

        cv2.imshow("MediaPipe Face & Object Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

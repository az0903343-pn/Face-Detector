"""Face detection (YuNet) + age and gender prediction (InsightFace genderage)."""
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

BASE = Path(__file__).parent
MAX_SIDE = 1280  # large photos are downscaled for speed and better detection


def model_path(name):
    """Find a model file in models/ or next to this script."""
    for path in (BASE / "models" / name, BASE / name):
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"Model file missing: {name}. Upload it to the repository.")


class FaceAnalyzer:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            model_path("face_detection_yunet.onnx"), "", (320, 320), 0.7, 0.3, 5000
        )
        self.session = ort.InferenceSession(
            model_path("genderage.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.lock = threading.Lock()  # the model is shared between users/threads

    def _age_gender(self, image, box):
        x, y, w, h = box
        # square crop around the face with some margin, resized to 96x96
        scale = 96 / (max(w, h) * 1.5)
        matrix = np.float32([
            [scale, 0, 48 - (x + w / 2) * scale],
            [0, scale, 48 - (y + h / 2) * scale],
        ])
        face = cv2.warpAffine(image, matrix, (96, 96))
        blob = cv2.dnn.blobFromImage(face, 1.0, (96, 96), (0, 0, 0), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})[0][0]
        logits = out[:2] - out[:2].max()
        probs = np.exp(logits) / np.exp(logits).sum()
        index = int(np.argmax(probs))
        gender = ("Female", "Male")[index]
        age = int(np.clip(round(float(out[2]) * 100), 0, 100))
        return age, gender, float(probs[index])

    def analyze(self, image, min_score=0.7):
        """image: BGR numpy array. Returns (possibly resized image, list of faces)."""
        height, width = image.shape[:2]
        if max(height, width) > MAX_SIDE:
            ratio = MAX_SIDE / max(height, width)
            image = cv2.resize(image, (int(width * ratio), int(height * ratio)))
            height, width = image.shape[:2]

        results = []
        with self.lock:
            self.detector.setScoreThreshold(float(min_score))
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(image)
            for face in faces if faces is not None else []:
                x, y, w, h = face[:4]
                if w < 10 or h < 10:
                    continue
                age, gender, confidence = self._age_gender(image, (x, y, w, h))
                results.append({
                    "box": (max(int(x), 0), max(int(y), 0), int(x + w), int(y + h)),
                    "age": age,
                    "gender": gender,
                    "gender_confidence": confidence,
                    "face_confidence": float(face[-1]),
                })
        return image, results


def draw(image, results):
    output = image.copy()
    thickness = max(2, output.shape[1] // 400)
    font_scale = max(0.5, output.shape[1] / 1200)
    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = (255, 140, 0) if r["gender"] == "Male" else (180, 60, 255)  # BGR
        label = f'{r["gender"]}, {r["age"]}'
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        top = max(y1 - th - 12, 0)
        cv2.rectangle(output, (x1, top), (x1 + tw + 10, top + th + 12), color, -1)
        cv2.putText(output, label, (x1 + 5, top + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return output

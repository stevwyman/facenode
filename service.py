# service.py  (angepasst, nutzt DeepFace.extract_faces)

import os
import threading
from hmac import compare_digest

from fastapi import FastAPI, File, Header, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np, cv2
from deepface import DeepFace

app = FastAPI(title="DeepFace‑Detection‑Service")
API_KEY = os.getenv("FACE_RECOGNITION_API_KEY", "").strip()
MAX_UPLOAD_BYTES = int(os.getenv("FACE_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("FACE_MAX_IMAGE_PIXELS", "40000000"))
MAX_IMAGE_EDGE = int(os.getenv("FACE_MAX_IMAGE_EDGE", "10000"))
_inference_lock = threading.BoundedSemaphore(1)

def _to_cv2_image(file_bytes: bytes) -> np.ndarray:
    """Konvertiert Bytes → OpenCV‑Bild (BGR)."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Bild konnte nicht dekodiert werden.")
    height, width = img.shape[:2]
    if width > MAX_IMAGE_EDGE or height > MAX_IMAGE_EDGE or width * height > MAX_IMAGE_PIXELS:
        raise ValueError("Bildabmessungen überschreiten das erlaubte Limit.")
    return img


def _require_api_key(x_api_key: str | None) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Dienst ist nicht sicher konfiguriert.")
    if not compare_digest((x_api_key or "").strip(), API_KEY):
        raise HTTPException(status_code=401, detail="Nicht autorisiert.")


def _read_upload(file: UploadFile) -> bytes:
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Datei ist zu groß.")
    return contents


@app.post("/detect")
def detect_faces(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    """
    Findet Gesichter UND berechnet deren mathematische Embeddings (Vektoren).
    Nutzt RetinaFace für die Suche und Facenet512 für die Wiedererkennung.
    """
    try:
        _require_api_key(x_api_key)
        img = _to_cv2_image(_read_upload(file))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Ungültiges Bild.")

    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Dienst ist ausgelastet. Bitte erneut versuchen.")
    try:
        detections = DeepFace.represent(
            img_path=img,
            model_name="Facenet512",
            detector_backend="retinaface",
            enforce_detection=False,
            align=True
        )
    except Exception:
        raise HTTPException(status_code=500, detail="Gesichtserkennung fehlgeschlagen.")
    finally:
        _inference_lock.release()

    result = []
    for det in detections:
        region = det.get('facial_area')
        embedding = det.get('embedding')
        confidence = det.get('face_confidence', 0.0)

        # Fake-Treffer filtern
        if region and confidence > 0 and embedding:
            result.append({
                "x": int(region["x"]),
                "y": int(region["y"]),
                "width": int(region["w"]),
                "height": int(region["h"]),
                "confidence": float(confidence),
                "embedding": embedding
            })

    return JSONResponse(content={"faces": result})

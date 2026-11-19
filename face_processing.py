"""
Findora AI — Face Processing Module
======================================
Handles face detection, alignment, quality checks, and embedding extraction.
Single source of truth for all face‑processing logic used by every other module.
"""

import logging
import numpy as np
from typing import Optional, List, Dict, Any

logger = logging.getLogger("findora.face_processing")


# ---------------------------------------------------------------------------
# Face extraction wrapper
# ---------------------------------------------------------------------------

def extract_faces_from_image(
    img_path: str,
    model_name: str = "ArcFace",
    detector_backend: str = "opencv",
    align: bool = True,
) -> List[Dict[str, Any]]:
    """
    Detect all faces in *img_path* and return their embeddings + metadata.

    Each element of the returned list contains:
        - embedding   : np.ndarray (512‑D, L2‑normalized)
        - facial_area : dict with x, y, w, h
        - confidence  : float  (detector confidence)

    Returns an empty list when no face is found.
    Raises on I/O errors (missing file, unreadable image).
    """
    from deepface import DeepFace  # lazy import — heavy

    results = DeepFace.represent(
        img_path=img_path,
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=False,
        align=align,
    )

    faces = []
    for r in results:
        emb = np.array(r["embedding"], dtype=np.float32)
        # L2‑normalize
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        else:
            logger.warning("Zero‑norm embedding for %s — skipping face", img_path)
            continue

        face_area = r.get("facial_area", {})
        confidence = r.get("face_confidence", 0.0)

        faces.append({
            "embedding": emb,
            "facial_area": face_area,
            "confidence": confidence,
        })

    return faces


# ---------------------------------------------------------------------------
# Primary‑face selection policies
# ---------------------------------------------------------------------------

def select_primary_face(
    faces: List[Dict[str, Any]],
    policy: str = "largest",
) -> Optional[Dict[str, Any]]:
    """
    Choose one face from a list returned by :func:`extract_faces_from_image`.

    Policies:
        ``"largest"``  — face with the biggest bounding‑box area (default).
        ``"most_confident"`` — face with the highest detector confidence.
        ``"only"`` — returns the face only if exactly one is detected,
                     otherwise returns ``None``.

    Returns ``None`` when *faces* is empty or the policy rejects the input.
    """
    if not faces:
        return None

    if len(faces) == 1:
        return faces[0]

    if policy == "only":
        # Refuse ambiguity
        return None

    if policy == "most_confident":
        return max(faces, key=lambda f: f.get("confidence", 0.0))

    # Default: largest bounding box
    def _area(f):
        fa = f.get("facial_area", {})
        return fa.get("w", 0) * fa.get("h", 0)

    return max(faces, key=_area)


# ---------------------------------------------------------------------------
# Convenience: single‑embedding extraction
# ---------------------------------------------------------------------------

def extract_embedding(
    img_path: str,
    model_name: str = "ArcFace",
    detector_backend: str = "opencv",
    align: bool = True,
    multi_face_policy: str = "largest",
) -> Optional[np.ndarray]:
    """
    Extract the L2‑normalized 512‑D embedding for the *primary* face in an
    image.  Returns ``None`` when no face passes detection + policy checks.

    This is the function every script should call instead of calling
    ``DeepFace.represent`` directly.
    """
    try:
        faces = extract_faces_from_image(
            img_path, model_name, detector_backend, align
        )
    except Exception as exc:
        logger.error("Face extraction failed for %s: %s", img_path, exc)
        return None

    primary = select_primary_face(faces, policy=multi_face_policy)
    if primary is None:
        return None
    return primary["embedding"]

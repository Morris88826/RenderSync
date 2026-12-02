"""S3FD face detector from face_alignment (A. Bulat, BSD-3-Clause), as vendored by Wav2Lip / SyncNet.
RenderSync keeps only box detection, the one thing SyncNet's face crop needs."""
import numpy as np

from .detection.sfd import FaceDetector


class BoxDetector:
    """detect(images) -> one (x1, y1, x2, y2) box per image (highest-scoring face), or None."""

    def __init__(self, weights_path: str, device: str = "cuda"):
        self.face_detector = FaceDetector(device=device, path_to_detector=weights_path)

    def detect(self, images: np.ndarray) -> list:
        """images [N, H, W, 3] float32, BGR, 0-255 (same input as Wav2Lip's FaceAlignment.get_detections_for_batch)."""
        images = images[..., ::-1]
        results = []
        for d in self.face_detector.detect_from_batch(images.copy()):
            if len(d) == 0:
                results.append(None)
                continue
            x1, y1, x2, y2 = map(int, np.clip(d[0], 0, None)[:-1])
            results.append((x1, y1, x2, y2))
        return results

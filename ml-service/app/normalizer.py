"""
Macenko Renk Normalizasyon Modülü
Colab kodlarından birebir aktarılmıştır.
Optik yoğunluk (OD) matrisini SVD ile çözerek
dokunun H&E sınır vektörlerini bulur ve referansa normalize eder.
"""

import numpy as np
from PIL import Image
from pathlib import Path


class MacenkoNormalizer:
    """
    Macenko (2009) Algoritması.
    """

    def __init__(self, alpha=1, beta=0.15):
        self.alpha = alpha
        self.beta = beta
        # Referans H&E matrisleri ve maksimum yoğunlukları
        self.HERef = np.array(
            [[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]]
        )
        self.maxCRef = np.array([1.9705, 1.0308])
        self.HE = None
        self.maxC = None

    def fit(self, img: np.ndarray):
        """Referans görüntüye kenetlenir."""
        img = img.astype(np.float64)
        OD = -np.log10((img + 1) / 256.0)
        ODhat = OD.reshape(-1, 3)
        ODhat = ODhat[~np.any(ODhat < self.beta, axis=1)]
        if len(ODhat) < 100:
            raise ValueError("Yetersiz doku hücresi.")

        _, eigvecs = np.linalg.eigh(np.cov(ODhat.T))
        eigvecs = eigvecs[:, [1, 2]]
        That = ODhat @ eigvecs
        phi = np.arctan2(That[:, 1], That[:, 0])

        vMin = eigvecs @ [
            np.cos(np.percentile(phi, self.alpha)),
            np.sin(np.percentile(phi, self.alpha)),
        ]
        vMax = eigvecs @ [
            np.cos(np.percentile(phi, 100 - self.alpha)),
            np.sin(np.percentile(phi, 100 - self.alpha)),
        ]
        self.HE = (
            np.array([vMin, vMax]).T
            if vMin[0] > vMax[0]
            else np.array([vMax, vMin]).T
        )
        C = np.linalg.lstsq(self.HE, OD.reshape(-1, 3).T, rcond=None)[0]
        self.maxC = np.percentile(C, 99, axis=1)

    def transform(self, img: np.ndarray) -> np.ndarray:
        """Görüntüyü referansa göre normalize eder."""
        if self.HE is None:
            return img
        OD = (-np.log10((img.astype(np.float64) + 1) / 256.0)).reshape(-1, 3)
        C = np.linalg.lstsq(self.HE, OD.T, rcond=None)[0]
        C = C * (self.maxCRef / self.maxC)[:, None]
        out = np.power(10, -self.HERef @ C) * 256.0 - 1.0
        return np.clip(out, 0, 255).astype(np.uint8).reshape(img.shape)


def normalize_patch(patch_np: np.ndarray, normalizer) -> np.ndarray:
    """Hata korumalı transform köprüsü."""
    if normalizer is None:
        return patch_np
    try:
        return normalizer.transform(patch_np)
    except Exception:
        return patch_np


def create_normalizer(method: str, reference_img_np: np.ndarray = None):
    """
    Normalizer oluşturur ve referans görüntüye fit eder.
    method: 'macenko' | 'none'
    """
    if method == "none" or method is None:
        return None

    if method == "macenko":
        normalizer = MacenkoNormalizer()
        if reference_img_np is not None:
            normalizer.fit(reference_img_np)
        return normalizer

    return None

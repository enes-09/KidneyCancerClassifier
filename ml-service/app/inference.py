"""
Tam İnferans Pipeline'ı
WSI görüntüsünden tahmin sonucu üretir:
  Görüntü → Patch Kesme → Doku Filtresi → Normalizasyon → Feature Extraction → CLAM Ensemble
"""

import torch
import torchvision.transforms as T
import timm
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional
from .clam_model import CLAM
from .normalizer import MacenkoNormalizer, normalize_patch

# ─── Sabitler ────────────────────────────────────────────────────────────────
CLASSES = ["Clearcell", "Papillary", "Chromophobe", "Oncocytoma", "Benign"]
NUM_CLASSES = 5
PATCH_SIZE = 256
PATCH_STEP = 256
TISSUE_THR = 0.30

# Encoder bilgileri
ENCODER_CONFIGS = {
    "resnet50": {"feat_dim": 2048, "is_vit": False, "timm_name": "resnet50"},
    "efficientnet_b3": {
        "feat_dim": 1536,
        "is_vit": False,
        "timm_name": "efficientnet_b3",
    },
    "vit_base_patch16_224": {
        "feat_dim": 768,
        "is_vit": True,
        "timm_name": "vit_base_patch16_224",
    },
    "vit_base_patch14_dinov2": {
        "feat_dim": 768,
        "is_vit": True,
        "timm_name": "vit_base_patch14_dinov2.lvd142m",
    },
}

# ImageNet normalizasyon transform'u
ENCODE_TRANSFORM = T.Compose(
    [
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def tissue_ratio(patch_arr: np.ndarray, white_thresh: int = 230) -> float:
    """Patch içerisindeki doku varlık oranını hesaplar [0, 1]."""
    white = (
        (patch_arr[:, :, 0] > white_thresh)
        & (patch_arr[:, :, 1] > white_thresh)
        & (patch_arr[:, :, 2] > white_thresh)
    )
    return 1.0 - white.mean()


class ModelManager:
    """
    Birden fazla encoder + normalizasyon konfigürasyonunu yönetir.
    Seçilen konfigürasyona göre modeli yükler ve tahmin yapar.
    """

    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.current_config: Optional[str] = None
        self.encoder = None
        self.clam_models: list = []
        self.normalizer = None
        self._encoder_tag: str = ""
        self._norm_method: str = ""
        self._feat_dim: int = 0

        # Model yüklemelerini hızlandırmak için RAM önbelleği
        self._model_cache = {}

        # Macenko referans için fit edilmiş normalizer cache
        self._macenko_normalizer: Optional[MacenkoNormalizer] = None
        self._reference_image_path: Optional[str] = None

        print(f"✓ ModelManager başlatıldı (device: {self.device})")

    def get_available_configs(self) -> list[dict]:
        """Mevcut model dosyalarını tarayıp kullanılabilir konfigürasyonları listeler."""
        configs = []
        for encoder_tag, enc_info in ENCODER_CONFIGS.items():
            for norm_method in ["none", "macenko", "vahadane"]:
                # En az bir fold dosyası var mı kontrol et
                pattern = f"best_clam_{encoder_tag}_{norm_method}_fold*.pth"
                fold_files = list(self.models_dir.glob(pattern))
                # Veya tek best dosyası var mı
                best_file = self.models_dir / f"best_clam_{encoder_tag}_{norm_method}.pth"

                if fold_files or best_file.exists():
                    configs.append(
                        {
                            "encoder": encoder_tag,
                            "norm_method": norm_method,
                            "feat_dim": enc_info["feat_dim"],
                            "fold_count": len(fold_files),
                            "has_best": best_file.exists(),
                            "display_name": f"{encoder_tag} + {norm_method}",
                        }
                    )
        return configs

    def load_config(self, encoder_tag: str, norm_method: str):
        """Belirtilen encoder + normalizasyon konfigürasyonunu yükler."""
        config_key = f"{encoder_tag}_{norm_method}"
        if self.current_config == config_key:
            print(f"ℹ️  Konfigürasyon zaten yüklü: {config_key}")
            return

        # RAM önbelleğinde var mı kontrol et (Hızlı Geçiş)
        if config_key in self._model_cache:
            print(f"→ {config_key} önbellekten (RAM) yükleniyor...")
            cache = self._model_cache[config_key]
            self.encoder = cache["encoder"]
            self.clam_models = cache["clam_models"]
            self.normalizer = cache["normalizer"]
            self._encoder_tag = encoder_tag
            self._norm_method = norm_method
            self._feat_dim = cache["feat_dim"]
            self.current_config = config_key
            print(f"✓ Önbellekten yüklendi: {config_key}")
            return

        enc_info = ENCODER_CONFIGS.get(encoder_tag)
        if enc_info is None:
            raise ValueError(f"Bilinmeyen encoder: {encoder_tag}")

        self._encoder_tag = encoder_tag
        self._norm_method = norm_method
        self._feat_dim = enc_info["feat_dim"]

        print(f"→ Encoder yükleniyor: {enc_info['timm_name']}...")

        # Encoder yükle
        if enc_info["is_vit"]:
            self.encoder = timm.create_model(
                enc_info["timm_name"],
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            )
        else:
            self.encoder = timm.create_model(
                enc_info["timm_name"], pretrained=True, num_classes=0
            )

        self.encoder = self.encoder.to(self.device).eval()

        # CLAM fold modellerini yükle
        self.clam_models = []
        for fold_idx in range(1, 6):
            path = (
                self.models_dir
                / f"best_clam_{encoder_tag}_{norm_method}_fold{fold_idx}.pth"
            )
            if path.exists():
                model = CLAM(
                    feat_dim=self._feat_dim, num_classes=NUM_CLASSES
                ).to(self.device)
                model.load_state_dict(
                    torch.load(path, map_location=self.device, weights_only=True)
                )
                model.eval()
                self.clam_models.append(model)

        # Tek best dosyası varsa ve fold dosyası yoksa onu yükle
        if not self.clam_models:
            best_path = (
                self.models_dir / f"best_clam_{encoder_tag}_{norm_method}.pth"
            )
            if best_path.exists():
                model = CLAM(
                    feat_dim=self._feat_dim, num_classes=NUM_CLASSES
                ).to(self.device)
                model.load_state_dict(
                    torch.load(best_path, map_location=self.device, weights_only=True)
                )
                model.eval()
                self.clam_models.append(model)

        if not self.clam_models:
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {encoder_tag}_{norm_method}"
            )

        # Normalizer ayarla
        if norm_method == "macenko":
            self.normalizer = self._get_macenko_normalizer()
        else:
            self.normalizer = None

        self.current_config = config_key

        # Önbelleğe kaydet
        self._model_cache[config_key] = {
            "encoder": self.encoder,
            "clam_models": self.clam_models,
            "normalizer": self.normalizer,
            "feat_dim": self._feat_dim
        }

        print(
            f"✓ Yüklendi: {encoder_tag} + {norm_method} "
            f"({len(self.clam_models)} fold, {self._feat_dim}-dim)"
        )

    def set_reference_image(self, img_path: str):
        """Macenko normalizasyon için referans görüntü ayarlar."""
        self._reference_image_path = img_path
        self._macenko_normalizer = None  # Cache'i temizle, yeniden fit edilecek

    def _get_macenko_normalizer(self) -> Optional[MacenkoNormalizer]:
        """Macenko normalizer'ı referans görüntüye fit eder."""
        if self._macenko_normalizer is not None:
            return self._macenko_normalizer

        normalizer = MacenkoNormalizer()

        # Referans görüntü varsa fit et
        if self._reference_image_path and Path(self._reference_image_path).exists():
            try:
                ref_img = np.array(
                    Image.open(self._reference_image_path).convert("RGB")
                )
                normalizer.fit(ref_img)
                self._macenko_normalizer = normalizer
                return normalizer
            except Exception as e:
                print(f"⚠️ Referans görüntüye fit edilemedi: {e}")

        # Referans yoksa varsayılan HE matrisleri ile çalış (fit edilmemiş)
        # Bu durumda normalize_patch orijinal görüntüyü döndürür
        return None

    def predict(self, image: Image.Image) -> dict:
        """
        Tam inference pipeline: Görüntü → Tahmin.
        Returns: {
            "predicted_class": str,
            "predicted_index": int,
            "confidence": float,
            "probabilities": {class_name: float, ...},
            "patch_count": int
        }
        """
        if not self.clam_models:
            raise RuntimeError("Model yüklenmemiş! Önce load_config() çağırın.")

        arr = np.array(image.convert("RGB"))
        H, W = arr.shape[:2]

        # Patch kesme + doku filtresi + normalizasyon + feature extraction
        patch_tensors = []
        total_patches = 0

        with torch.no_grad():
            batch_imgs = []

            for y in range(0, H - PATCH_SIZE + 1, PATCH_STEP):
                for x in range(0, W - PATCH_SIZE + 1, PATCH_STEP):
                    p = arr[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                    total_patches += 1

                    if tissue_ratio(p) < TISSUE_THR:
                        continue

                    # Normalizasyon
                    p_norm = normalize_patch(p, self.normalizer)

                    # Transform
                    img_pil = Image.fromarray(p_norm)
                    batch_imgs.append(ENCODE_TRANSFORM(img_pil))

                    # Batch olarak feature extraction (hız optimizasyonu)
                    if len(batch_imgs) >= 64:
                        batch_tensor = torch.stack(batch_imgs).to(self.device)
                        feats = self.encoder(batch_tensor).cpu()
                        patch_tensors.append(feats)
                        batch_imgs = []

            # Kalan batch'i işle
            if batch_imgs:
                batch_tensor = torch.stack(batch_imgs).to(self.device)
                feats = self.encoder(batch_tensor).cpu()
                patch_tensors.append(feats)

        if not patch_tensors:
            return {
                "predicted_class": "Insufficient Tissue",
                "predicted_index": -1,
                "confidence": 0.0,
                "probabilities": {cls: 0.0 for cls in CLASSES},
                "patch_count": 0,
                "total_patches": total_patches,
            }

        all_feats = torch.cat(patch_tensors, dim=0).to(self.device)

        # 5-Fold Ensemble Prediction
        all_probs = []
        with torch.no_grad():
            for model in self.clam_models:
                logits, _, _, _ = model(all_feats, training=False)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                all_probs.append(probs)

        avg_probs = np.mean(all_probs, axis=0)
        pred_idx = int(avg_probs.argmax())

        return {
            "predicted_class": CLASSES[pred_idx],
            "predicted_index": pred_idx,
            "confidence": float(avg_probs[pred_idx]),
            "probabilities": {
                cls: float(avg_probs[i]) for i, cls in enumerate(CLASSES)
            },
            "patch_count": int(all_feats.shape[0]),
            "total_patches": total_patches,
        }

    def predict_with_attention(self, image: Image.Image) -> dict:
        """
        Tahmin + Attention ağırlıkları döndürür (Heatmap için gerekli).
        """
        if not self.clam_models:
            raise RuntimeError("Model yüklenmemiş!")

        arr = np.array(image.convert("RGB"))
        H, W = arr.shape[:2]

        patch_tensors = []
        patch_coords = []
        batch_imgs = []
        batch_coords = []
        total_patches = 0

        with torch.no_grad():
            for y in range(0, H - PATCH_SIZE + 1, PATCH_STEP):
                for x in range(0, W - PATCH_SIZE + 1, PATCH_STEP):
                    p = arr[y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                    total_patches += 1

                    if tissue_ratio(p) < TISSUE_THR:
                        continue

                    p_norm = normalize_patch(p, self.normalizer)
                    img_pil = Image.fromarray(p_norm)
                    batch_imgs.append(ENCODE_TRANSFORM(img_pil))
                    batch_coords.append((y, x))

                    if len(batch_imgs) >= 64:
                        batch_tensor = torch.stack(batch_imgs).to(self.device)
                        feats = self.encoder(batch_tensor).cpu()
                        patch_tensors.append(feats)
                        patch_coords.extend(batch_coords)
                        batch_imgs = []
                        batch_coords = []

            if batch_imgs:
                batch_tensor = torch.stack(batch_imgs).to(self.device)
                feats = self.encoder(batch_tensor).cpu()
                patch_tensors.append(feats)
                patch_coords.extend(batch_coords)

        if not patch_tensors:
            return None

        all_feats = torch.cat(patch_tensors, dim=0).to(self.device)

        # İlk fold modeli ile attention al (hız için ensemble yerine tek model)
        with torch.no_grad():
            # Ensemble prediction
            all_probs = []
            for model in self.clam_models:
                logits, _, _, _ = model(all_feats, training=False)
                probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                all_probs.append(probs)

            avg_probs = np.mean(all_probs, axis=0)
            pred_idx = int(avg_probs.argmax())

            # Attention map (ilk model)
            _, A, _, _ = self.clam_models[0](all_feats, training=False)
            attn = A[:, pred_idx].cpu().numpy()

        return {
            "prediction": {
                "predicted_class": CLASSES[pred_idx],
                "predicted_index": pred_idx,
                "confidence": float(avg_probs[pred_idx]),
                "probabilities": {
                    cls: float(avg_probs[i]) for i, cls in enumerate(CLASSES)
                },
                "patch_count": int(all_feats.shape[0]),
                "total_patches": total_patches,
            },
            "attention_weights": attn,
            "patch_coords": patch_coords,
            "image_shape": (H, W),
        }

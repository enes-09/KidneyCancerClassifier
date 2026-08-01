"""
Attention Heatmap Üretim Modülü (Optimize Edilmiş)
Modelin kararı verirken slaydın neresine odaklandığını görselleştirir.
Yüksek çözünürlüklü slaytlarda bellek tükenmesini (freeze/donma) önlemek için optimize edilmiştir.
"""

import io
import base64
import numpy as np
import matplotlib

matplotlib.use("Agg")  # GUI olmayan backend
import matplotlib.pyplot as plt
from PIL import Image

PATCH_SIZE = 256
ALPHA_OVERLAY = 0.5


def generate_heatmap_base64(
    image: Image.Image,
    attention_weights: np.ndarray,
    patch_coords: list[tuple[int, int]],
    image_shape: tuple[int, int],
) -> str:
    """
    Attention ağırlıklarından heatmap overlay üretir ve Base64 olarak döner.
    Bellek donmalarını engellemek için grid tabanlı düşük çözünürlüklü işlem yapar.

    Args:
        image: Orijinal WSI görüntüsü
        attention_weights: [K] boyutlu dikkat ağırlıkları
        patch_coords: [(y, x), ...] patch koordinatları
        image_shape: (H, W) orijinal görüntü boyutları (Yükseklik, Genişlik)

    Returns:
        Base64 encoded JPEG string
    """
    H_orig, W_orig = image_shape

    # 1. Hedef boyutları hesapla (maksimum 1024 piksel)
    max_dim = 1024
    if max(W_orig, H_orig) > max_dim:
        ratio = max_dim / max(W_orig, H_orig)
        target_W = int(W_orig * ratio)
        target_H = int(H_orig * ratio)
    else:
        target_W = W_orig
        target_H = H_orig

    # 2. Orijinal görüntüyü hedef boyuta düşür
    img_resized = image.copy()
    if img_resized.size != (target_W, target_H):
        img_resized = img_resized.resize((target_W, target_H), Image.LANCZOS)
    arr_resized = np.array(img_resized.convert("RGB"))

    # 3. Düşük çözünürlüklü bir grid matrisi oluştur (Bellek tasarrufu için kritik adım)
    step = PATCH_SIZE
    grid_rows = int(np.ceil(H_orig / step))
    grid_cols = int(np.ceil(W_orig / step))
    hmap_grid = np.zeros((grid_rows, grid_cols), dtype=np.float32)
    cnt_grid = np.zeros((grid_rows, grid_cols), dtype=np.float32)

    # Ağırlıkları 0-1 arasına normalize et
    attn = attention_weights.copy()
    attn_min = attn.min()
    attn_max = attn.max()
    if attn_max - attn_min > 1e-8:
        attn = (attn - attn_min) / (attn_max - attn_min)
    else:
        attn = np.zeros_like(attn)

    # Patç koordinatlarını grid matrisine yerleştir
    for (y, x), score in zip(patch_coords, attn):
        r = int(y // step)
        c = int(x // step)
        if 0 <= r < grid_rows and 0 <= c < grid_cols:
            hmap_grid[r, c] += score
            cnt_grid[r, c] += 1.0

    # Üst üste binen bölgeler varsa ortalamasını al
    hmap_grid = np.divide(hmap_grid, cnt_grid, where=cnt_grid > 0, out=np.zeros_like(hmap_grid))

    # 4. Bu küçük grid matrisini PIL kullanarak yumuşak şekilde (Bilinear) hedef boyuta büyüt
    hmap_img = Image.fromarray(hmap_grid, mode='F')
    hmap_resized = hmap_img.resize((target_W, target_H), Image.BILINEAR)
    hmap_resized_arr = np.array(hmap_resized)

    # 5. Renk haritasını (RdBu_r) sadece bu hedef boyuttaki matrise uygula (Çok hızlıdır)
    colormap = plt.colormaps["RdBu_r"]
    hmap_rgb = (colormap(hmap_resized_arr)[:, :, :3] * 255).astype(np.uint8)

    # 6. Orijinal küçük resimle haritayı birleştir (Overlay)
    overlay = (arr_resized * (1 - ALPHA_OVERLAY) + hmap_rgb * ALPHA_OVERLAY).astype(np.uint8)
    overlay_img = Image.fromarray(overlay)

    # 7. JPEG tampon belleğine kaydet ve Base64 kodla
    buffer = io.BytesIO()
    overlay_img.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def generate_comparison_base64(
    original: Image.Image,
    attention_weights: np.ndarray,
    patch_coords: list[tuple[int, int]],
    image_shape: tuple[int, int],
    predicted_class: str,
) -> dict[str, str]:
    """
    Orijinal ve heatmap overlay'i yan yana üretir.
    """
    H_orig, W_orig = image_shape
    max_dim = 1024
    if max(W_orig, H_orig) > max_dim:
        ratio = max_dim / max(W_orig, H_orig)
        target_W = int(W_orig * ratio)
        target_H = int(H_orig * ratio)
    else:
        target_W = W_orig
        target_H = H_orig

    orig_resized = original.copy()
    if orig_resized.size != (target_W, target_H):
        orig_resized = orig_resized.resize((target_W, target_H), Image.LANCZOS)

    orig_buffer = io.BytesIO()
    orig_resized.save(orig_buffer, format="JPEG", quality=85)
    orig_buffer.seek(0)
    orig_b64 = base64.b64encode(orig_buffer.getvalue()).decode("utf-8")

    # Heatmap Base64
    heatmap_b64 = generate_heatmap_base64(
        original, attention_weights, patch_coords, image_shape
    )

    return {"original": orig_b64, "heatmap": heatmap_b64}

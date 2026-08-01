"""
FastAPI ML Servisi — Böbrek Kanseri Sınıflandırma
Endpoint'ler:
  GET  /health                — Servis sağlık kontrolü
  GET  /models                — Kullanılabilir model konfigürasyonları
  POST /load-model            — Belirli bir model konfigürasyonunu yükle
  POST /predict               — Görüntü yükle, tahmin al
  POST /predict-with-heatmap  — Görüntü yükle, tahmin + heatmap al
"""

import os
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import io

from .inference import ModelManager
from .heatmap import generate_heatmap_base64, generate_comparison_base64

# ─── Ayarlar ─────────────────────────────────────────────────────────────────
MODELS_DIR = os.environ.get("MODELS_DIR", str(Path(__file__).parent.parent / "models"))
Image.MAX_IMAGE_PIXELS = None  # Büyük WSI dosyalarının açılabilmesi için


# ─── Uygulama Yaşam Döngüsü ─────────────────────────────────────────────────
model_manager: ModelManager = None  # type: ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlatılırken ModelManager'ı oluşturur."""
    global model_manager
    model_manager = ModelManager(MODELS_DIR)
    print(f"✓ ML Servisi başlatıldı. Model dizini: {MODELS_DIR}")

    # Kullanılabilir konfigürasyonları listele
    configs = model_manager.get_available_configs()
    if configs:
        print(f"✓ {len(configs)} model konfigürasyonu bulundu:")
        for c in configs:
            print(f"  • {c['display_name']} ({c['fold_count']} fold)")
    else:
        print("⚠️  Hiçbir model dosyası bulunamadı! models/ klasörüne .pth dosyalarını koyun.")

    yield
    print("ML Servisi kapatılıyor...")


# ─── FastAPI Uygulaması ──────────────────────────────────────────────────────
app = FastAPI(
    title="Kidney Cancer Classifier — ML Service",
    description="Böbrek kanseri alt tipi sınıflandırma API'si (CLAM + DINOv2/ResNet)",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS ayarları (Spring Boot ve React ile iletişim)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Endpoint'ler ────────────────────────────────────────────────────────────


@app.get("/health")
async def health_check():
    """Servis sağlık kontrolü."""
    return {
        "status": "healthy",
        "current_model": model_manager.current_config,
        "device": str(model_manager.device),
    }


@app.get("/models")
async def list_models():
    """Kullanılabilir model konfigürasyonlarını listeler."""
    configs = model_manager.get_available_configs()
    return {
        "models": configs,
        "current": model_manager.current_config,
    }


@app.post("/load-model")
async def load_model(encoder: str = Form(...), norm_method: str = Form(...)):
    """Belirli bir encoder + normalizasyon konfigürasyonunu yükler."""
    try:
        start = time.time()
        model_manager.load_config(encoder, norm_method)
        elapsed = time.time() - start
        return {
            "status": "loaded",
            "config": f"{encoder}_{norm_method}",
            "load_time_seconds": round(elapsed, 2),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Görüntü yükle → Tahmin al.
    Multipart form-data ile görüntü gönderilir.
    """
    if model_manager.current_config is None:
        raise HTTPException(
            status_code=400,
            detail="Model yüklenmemiş! Önce /load-model endpoint'ini çağırın.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        start = time.time()
        result = model_manager.predict(image)
        elapsed = time.time() - start

        result["inference_time_seconds"] = round(elapsed, 2)
        result["model_config"] = model_manager.current_config
        result["filename"] = file.filename

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin hatası: {str(e)}")


@app.post("/predict-with-heatmap")
async def predict_with_heatmap(file: UploadFile = File(...)):
    """
    Görüntü yükle → Tahmin + Attention Heatmap al.
    Heatmap Base64 encoded JPEG olarak döner.
    """
    if model_manager.current_config is None:
        raise HTTPException(
            status_code=400,
            detail="Model yüklenmemiş! Önce /load-model endpoint'ini çağırın.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        start = time.time()
        attn_result = model_manager.predict_with_attention(image)
        elapsed_predict = time.time() - start

        if attn_result is None:
            return {
                "predicted_class": "Yetersiz Doku",
                "predicted_index": -1,
                "confidence": 0.0,
                "probabilities": {},
                "patch_count": 0,
                "heatmap": None,
                "original": None,
            }

        start_hm = time.time()
        images_b64 = generate_comparison_base64(
            image,
            attn_result["attention_weights"],
            attn_result["patch_coords"],
            attn_result["image_shape"],
            attn_result["prediction"]["predicted_class"],
        )
        elapsed_hm = time.time() - start_hm

        response = attn_result["prediction"].copy()
        response["heatmap"] = images_b64["heatmap"]
        response["original"] = images_b64["original"]
        response["inference_time_seconds"] = round(elapsed_predict, 2)
        response["heatmap_time_seconds"] = round(elapsed_hm, 2)
        response["total_time_seconds"] = round(elapsed_predict + elapsed_hm, 2)
        response["model_config"] = model_manager.current_config
        response["filename"] = file.filename

        return response
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Tahmin + Heatmap hatası: {str(e)}"
        )

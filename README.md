# 🔬 Kidney Cancer Classifier — Web Application

CLAM (Clustering-Constrained Attention MIL) tabanlı böbrek kanseri alt tipi sınıflandırma web uygulaması.

## Mimari

```
React (5173) ──► Spring Boot (8080) ──► FastAPI ML Service (8000)
```

## Hızlı Başlangıç

### 1. Model Dosyalarını Yerleştir

Google Drive'daki `KidneyCancerProject/models/` klasöründen tüm `.pth` dosyalarını indir ve şuraya koy:

```
ml-service/models/
```

### 2. ML Servisini Başlat (Terminal 1)

```bash
cd ml-service
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Spring Boot Backend'i Başlat (Terminal 2)

```bash
cd backend
mvn spring-boot:run
```

### 4. React Frontend'i Başlat (Terminal 3)

```bash
cd frontend
npm install
npm run dev
```

### 5. Tarayıcıda Aç

```
http://localhost:5173
```

## Kullanım

1. Sol panelden bir **model konfigürasyonu** seç (ör: `vit_base_patch14_dinov2 + macenko`)
2. Patoloji slayt görüntüsünü **sürükle & bırak** veya tıklayarak yükle
3. İstersen **gerçek sınıfı** seç (doğru/yanlış kontrolü için)
4. **"Tahmin + Heatmap"** veya **"Hızlı Tahmin"** butonuna tıkla
5. Sonuçları incele: sınıf tahmini, güven skoru, olasılık dağılımı, attention heatmap

## Desteklenen Modeller

| Encoder | Boyut | Normalizasyon |
|---------|-------|---------------|
| ResNet-50 | 2048-dim | none |
| EfficientNet-B3 | 1536-dim | none |
| ViT-Base-16 | 768-dim | none |
| DINOv2 | 768-dim | none, macenko |

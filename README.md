#  Kidney Cancer Classifier — Web Application

CLAM (Clustering-Constrained Attention Multiple Instance Learning) tabanlı, Whole Slide Image (WSI) patoloji slaytları üzerinden böbrek kanseri alt tipi sınıflandırması yapan ve açıklanabilir dikkat haritası (attention heatmap) üreten uçtan uca web uygulaması.


## Proje Posteri
![Proje Posteri](poster.png)

---

##  Mimari & Port Tanımları

    React / Vite (5173) ──► Spring Boot (8080) ──► FastAPI ML Service (8000)

* **ML Servisi (FastAPI / Python):** http://localhost:8000
* **Backend (Spring Boot / Java):** http://localhost:8080
* **Frontend (React / Vite):** http://localhost:5173

---

##  Veri Seti & Colab Model Eğitimi

* **Veri Seti:** Projede kullanılan veri setine [https://bmirds.github.io/KidneyCancer/] adresinden ulaşabilirsiniz.
* **Model Eğitimi (Google Colab):** WSI patch kesme, renk normalizasyonu, özellik çıkarımı (feature extraction) ve 5-Fold CLAM model eğitim adımlarını içeren Colab not defterine ve ilgili proje klasörüne [https://drive.google.com/drive/folders/1PPJ91NYqDPLQoDuXCMJtlyKzsMpl_9-G?usp=sharing] üzerinden erişebilirsiniz.

---

##  Hızlı Başlangıç & Çalıştırma Kılavuzu

### Ön Koşullar
* **Python 3.9+**
* **Java JDK 17+** & **Apache Maven 3.6+**
* **Node.js 18+** & **NPM**

### 1. Model Ağırlıklarını (.pth) Yerleştir
Google Drive üzerindeki `KidneyCancerProject_Final/ Model_Ağirliklari` klasöründen indirilen `.pth` uzantılı model ağırlık dosyalarını şu klasörün altına yerleştirin:

    ml-service/models/

*(Not: `ml-service/models/` klasöründe en az bir `.pth` model dosyası bulunmadan ML servisi başlatılamaz.)*

### 2. ML Servisini Başlat (Terminal 1 — Port 8000)

    cd ml-service
    pip install -r requirements.txt
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

### 3. Spring Boot Backend'i Başlat (Terminal 2 — Port 8080)

    cd backend
    mvn clean install
    mvn spring-boot:run

### 4. React Frontend'i Başlat (Terminal 3 — Port 5173)

    cd frontend
    npm install
    npm run dev

Uygulamaya tarayıcıdan erişin: http://localhost:5173

---

##  Kullanım Adımları

1. Sol panelden bir **model konfigürasyonu** seçin (Ör: `vit_base_patch14_dinov2 + macenko`).
2. Patoloji slayt görüntüsünü **sürükle & bırak** yöntemiyle veya tıklayarak yükleyin.
3. İsterseniz **gerçek sınıfı** seçin (Doğruluk kontrolü için).
4. **"Tahmin + Heatmap"** veya **"Hızlı Tahmin"** butonuna tıklayın.
5. Sonuçları inceleyin: Sınıf tahmini, güven skoru, olasılık dağılımı ve Attention Heatmap.

---

##  Desteklenen Model Konfigürasyonları

| Encoder Backbone | Özellik Boyutu | Desteklenen Normalizasyon |
|------------------|----------------|---------------------------|
| **ResNet-50** | 2048-dim | `none` |
| **EfficientNet-B3** | 1536-dim | `none` |
| **ViT-Base-16** | 768-dim | `none` |
| **DINOv2** | 768-dim | `none`, `macenko` |
# Kidney Cancer Classifier

An academic computer vision application for renal cancer subtype classification from whole-slide histopathology images (WSIs). The project combines weakly supervised multiple instance learning (CLAM-MIL), encoder comparison and an interactive interface for visualizing predictions and attention heatmaps.

## Project overview

- Classifies five renal cancer subtypes using slide-level labels and gigapixel images.
- Evaluates feature extractors and tissue filtering using cross-validation and an independent test set.
- Integrates a Python/PyTorch inference service, a Java/Spring Boot backend and a React frontend.
- Displays predicted classes, confidence scores, probability distributions and attention heatmaps.

## Experimental results

| Encoder | Metric | Reported independent-test result |
| --- | --- | --- |
| Frozen ViT-Base | Macro F1 | 74.09% |
| DINOv2 | Macro AUC | 96.92% |

These results use different metrics. Consult the training materials and evaluation configuration when interpreting or reproducing them.

![Academic project poster](poster.png)

## Architecture

```mermaid
flowchart LR
  A[React / Vite :5173] --> B[Spring Boot :8080]
  B --> C[FastAPI / PyTorch :8000]
  C --> D[CLAM inference and attention visualization]
```

| Service | Technology | Port |
| --- | --- | --- |
| Frontend | React, Vite | 5173 |
| Backend | Java, Spring Boot | 8080 |
| ML service | Python, FastAPI, PyTorch | 8000 |

## Data and training materials

- [Kidney cancer dataset](https://bmirds.github.io/KidneyCancer/)
- [Colab training materials and model weights](https://drive.google.com/drive/folders/1PPJ91NYqDPLQoDuXCMJtlyKzsMpl_9-G?usp=sharing)

The training workflow includes patch extraction, color normalization, feature extraction and five-fold CLAM training.

## Local setup

Prerequisites are Python 3.9+, JDK 17+, Maven 3.6+ and Node.js 20.19+ (20.x) or 22.12+ with npm. Model weights must be available before the inference service can start.

Place the required .pth files from the training-materials folder in `ml-service/models/`.

From the repository root, open three terminals.

**ML service**

```bash
cd ml-service
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Java backend**

```bash
cd backend
mvn clean install
mvn spring-boot:run
```

**React frontend**

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> in your browser.

## Using the application

1. Select an encoder and normalization configuration.
2. Upload an appropriate slide image.
3. Optionally select the ground-truth class when evaluating a labeled sample.
4. Run fast prediction or prediction with an attention heatmap.
5. Inspect the class probabilities and attention visualization.

## Supported encoders

| Backbone | Feature dimensions | Normalization |
| --- | ---: | --- |
| ResNet-50 | 2048 | None |
| EfficientNet-B3 | 1536 | None |
| ViT-Base-16 | 768 | None |
| DINOv2 | 768 | None, Macenko |

## Scope

This is an academic research prototype for evaluating machine learning methods. Use appropriately licensed public or de-identified research samples. The system has not been established as a clinical diagnostic tool.

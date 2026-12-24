# 🐳 Chest X-Ray Pneumonia Detection with PyTorch and Docker

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-orange.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-teal.svg)]()
[![Docker](https://img.shields.io/badge/Docker-blue.svg)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Chest X-Ray Pneumonia Detection with PyTorch and Docker** is a deep learning project that classifies chest X-ray images as **PNEUMONIA** or **NORMAL** using four CNN architectures - **AlexNet**, **DenseNet**, **EfficientNet**, and **ResNet** - fully containerized with **Docker** for easy deployment. Each model is fine-tuned on ImageNet weights with single-channel grayscale input and served through a **FastAPI** API with per-model prediction endpoints.

---

## ✨ Key Features

### 🎯 1. Four CNN Architectures
- **AlexNet**, **DenseNet (densenet201)**, **EfficientNet**, and **ResNet (ResNet50)**.
- Each model trained, evaluated, and deployed independently.

### ⚡ 2. Docker Containerization
- Single `Dockerfile` builds a deployable image from `pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel`.
- Runs the FastAPI service on port `8000` inside the container.

### 🔍 3. Grayscale Input Adaptation
- First convolution layer replaced with a single-channel (`1 → 64`) convolution for grayscale X-rays.
- Final classifier head replaced with a 2-class output layer.

### 📊 4. Per-Model Deployment Modules
- Each model folder ships both an `Inference_*.py` (prediction logic) and a `Deployment_*.py` (standalone FastAPI app).

### ⚡ 5. Multi-Endpoint FastAPI Service
- Central `Deployment.py` exposes `/predict_alexnet/`, `/predict_densenet/`, `/predict_efficient_net/`, and `/predict_resnet/`.
- Accepts base64-encoded images and returns the predicted class.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Chest X-Ray Image base64] --> B[FastAPI Deployment.py]
    B --> C[AlexNet / DenseNet / EfficientNet / ResNet]
    C --> D[Softmax argmax + Label Encoder]
    D --> E[PNEUMONIA / NORMAL]
    F[Dockerfile build] --> G[Docker run -p 8000:8000]
    G --> B
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Deep Learning**: PyTorch 2.7, torchvision 0.22
- **Model Architectures**: AlexNet, DenseNet-201, EfficientNet, ResNet-50 (ImageNet-pretrained)

### Data & Processing
- **Image Processing**: Pillow 11.2.1
- **Preprocessing**: Data resizing, data augmentation, label encoding notebooks

### API / Interface
- **Web API**: FastAPI 0.115.12 + Uvicorn 0.34.2
- **Utilities**: scikit-learn 1.6.1, joblib 1.4.2, pydantic 2.11.3

### Deployment
- **Containerization**: Docker (from `pytorch/pytorch:2.6.0-cuda11.8-cudnn9-devel`)
- **Port**: Service exposed on port `8000`

---

## 🚀 Getting Started

### Prerequisites
- **Docker**
- **Dataset**: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) - download from Kaggle and place it in the project.

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Chest-X-Ray-Pneumonia-Detection-with-PyTorch-and-Docker.git
cd Chest-X-Ray-Pneumonia-Detection-with-PyTorch-and-Docker
```

### 2. Build the Docker Image
```bash
docker build -t pneumonia-detection .
```

### 3. Run the Container
```bash
docker run -p 8000:8000 pneumonia-detection
```
The service will be available at **http://localhost:8000** (docs UI at `/docs`).

### 4. Local Development Setup
```bash
# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # For Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 5. Train & Evaluate a Model
Training and evaluation are driven by the Jupyter notebooks (one per architecture):
```bash
# Data preparation notebooks
# notebooks/Preprocessing/Data_Resizing.ipynb
# notebooks/Preprocessing/Data_Augmentation.ipynb
# notebooks/Preprocessing/label_encoder.ipynb

# Training notebooks
# notebooks/Training/Resnet.ipynb     (or Alexnet / Densenet / Efficient_net)
```

### 6. Run the API Locally
```bash
uvicorn Deployment:app --reload
```
POST a base64-encoded image to any of the four `/predict_*` endpoints, or run a single-model server with `python Resnet/Deployment_resnet.py`.

---

## 🧪 Testing & Verification

No automated test suite is included; verify the pipeline as follows:

- **Container**: confirm the image builds and the container serves `/docs` at `http://localhost:8000`.
- **API**: POST a base64 X-ray image to `/predict_resnet/` (or any endpoint) and confirm a PNEUMONIA / NORMAL prediction.
- **Training**: review accuracy/loss curves and confusion matrices in the training notebooks.

---

## 📏 Measured results

The training notebooks in this repo report these scores on the 624-image test set:

| Model | Accuracy | Pneumonia recall | Specificity (normal X-rays found) | Macro F1 |
|---|---|---|---|---|
| AlexNet | 0.72 | 0.99 | 0.26 | 0.62 |
| DenseNet-201 | 0.82 | 1.00 | 0.53 | 0.78 |
| ResNet-50 | 0.81 | 1.00 | 0.50 | 0.77 |
| EfficientNet | 0.84 | 1.00 | 0.58 | 0.81 |

These models find almost every pneumonia case but wrongly flag 42% to 74% of normal X-rays as pneumonia. Validation used only 16 images, and the train/test overlap described below was not checked for these runs.

### Benchmark in the sibling repo

The scores below are for **different, retrained models**, not the ones in this repo. A leakage-free benchmark of the same four architecture families lives in
[pneumonia_vs_normal_with_mlflow](https://github.com/MarwanAbdellah/pneumonia_vs_normal_with_mlflow) (one patient-grouped split, the official 624-image test set, 3 seeds, threshold 0.5):

| Model | Test AUROC | Accuracy | Pneumonia recall | Specificity |
|---|---|---|---|---|
| alexnet | 0.981 ± 0.004 | 0.923 ± 0.010 | 0.958 ± 0.038 | 0.863 ± 0.037 |
| densenet121 | 0.984 ± 0.004 | 0.931 ± 0.007 | 0.986 ± 0.008 | 0.838 ± 0.030 |
| efficientnet | 0.981 ± 0.002 | 0.928 ± 0.009 | 0.980 ± 0.004 | 0.842 ± 0.024 |
| resnet | 0.983 ± 0.003 | 0.933 ± 0.011 | 0.974 ± 0.013 | 0.865 ± 0.050 |

Mean ± std over seeds. The benchmark uses torchvision `densenet121`, `efficientnet_b0`, `resnet50` and `alexnet`, so it is not identical to the DenseNet-201 mentioned above. All four land at about 0.98 AUROC; the weak spot is specificity (7-20% of normal X-rays flagged as pneumonia).

**Check your data split before trusting any accuracy.** The shared preprocessing notebooks resize every split and augment/oversample NORMAL training images. In the sibling repo's data the resized `train/` folder ended up containing copies of every val/test image, which makes test numbers meaningless. Before training, confirm that no file name or patient ID (`personNNN_...`, `IM-XXXX`) appears in both train and test, and split by patient, not by image.

## 📁 Project Structure

```text
Chest-X-Ray-Pneumonia-Detection-with-PyTorch-and-Docker/
├── Alexnet/
│   ├── Inference_alexnet.py       # AlexNet inference
│   └── Deployment_alexnet.py      # AlexNet standalone FastAPI app
├── Densenet/
│   ├── Inference_densenet.py      # DenseNet-201 inference
│   └── Deployment_densenet.py
├── Efficient_net/
│   ├── Inference_effinet.py       # EfficientNet inference
│   └── Deployment_effinet.py
├── Resnet/
│   ├── Inference_resnet.py        # ResNet-50 inference
│   └── Deployment_resnet.py
├── notebooks/
│   ├── Preprocessing/             # Data resizing, augmentation, label encoding
│   └── Training/                  # Loading data + training per architecture
├── Deployment.py                  # Central FastAPI deployment API
├── label_encoder.pkl              # Shared label encoder (joblib)
├── Dockerfile                     # Containerized deployment
├── requirements.txt               # PDM-generated dependency lock
├── .vscode/
├── .gitignore
└── README.md
```

> Note: trained model weights (`*.pth`) live inside each `models/` subfolder and are gitignored.

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

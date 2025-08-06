# 🩺 InvisiMark – Skin Cancer Detection Web App

InvisiMark is an AI-powered web application that assists in the **early detection of skin cancer** (malignant vs. benign) from dermoscopic images using deep learning. It provides an intuitive interface for users to upload lesion images and receive instant predictions backed by a MobileNetV2-based Convolutional Neural Network (CNN) model.

---

## 🚀 Features

- 🔬 **Deep Learning Model** – Powered by **MobileNetV2** with **focal loss** to handle class imbalance
- 🖼️ **Image Upload Interface** – Accepts dermoscopic images for real-time prediction
- 📈 **Accurate Classification** – Trained on ISIC 2016/2017 dataset for robust performance
- 🌐 **Responsive Web App** – Clean, medical-grade UI with intuitive navigation
- 🗂️ **Multiple Tools** – Includes:
  - Skin cancer detection module
  - Symptoms-based preliminary assessment
  - Guidance roadmap after detection
  - List of available medical professionals

---

## 🧠 Model Architecture

- **Base Model**: MobileNetV2
- **Loss Function**: Focal Loss (to combat data imbalance)
- **Metrics**: Accuracy, Precision, Recall, AUC
- **Dataset**: [ISIC 2016 / 2017 Challenge Dataset](https://challenge.isic-archive.com/)
- **Preprocessing**: Resizing, normalization, augmentation (flip, rotation, etc.)

---

## 🖥️ Tech Stack

| Layer       | Technology Used              |
|-------------|------------------------------|
| Frontend    | HTML, CSS, JavaScript        |
| Backend     | Flask (Python)               |
| Model       | TensorFlow/Keras             |
| APIs        | Flask API for prediction     |
| Others      | Matplotlib, NumPy, OpenCV, fpdf, speechrecognition (for extensions) |

---

## 📷 Web UI Preview

- 🧭 Top Navigation Bar (Logo, App Name, Contact)
- 🎴 Flipping Home Banner with Tagline
- 🪪 Four Feature Cards:
  - 🧪 Detection
  - 📝 Symptoms-Based Tool
  - 🧭 Roadmap
  - 👨‍⚕️ Doctor Directory

---

## 📂 Project Structure


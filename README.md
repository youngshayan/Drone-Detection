# 🚁 Drone Detector – Real-Time and offline drone Detection System

A **real-time and offline drone detection system** built with **YOLOv8**, **PyTorch**, and **OpenCV**, wrapped in a user-friendly **Tkinter GUI**.
This project allows offline detection from videos/images as well as real-time detection using webcam or external cameras.

---

## ✨ Features

* 🎯 **YOLOv8-based deep learning model** trained for drone detection
* 🎥 **Real-time detection** from webcam or external video sources
* 📂 **Offline detection** from local video and image files
* 📊 Live status panel showing:

  * FPS (Frames per Second)
  * Detection counts
  * Recording status
* 🛠 Adjustable settings:

  * Confidence threshold slider
  * Frame size scaling
  * Model selection (YOLO pretrained or fine-tuned model)
* 💾 **Video recording** with bounding boxes drawn on frames
* 🖥 Modern **Tkinter GUI** with responsive design

---

## 🖼 Previews

![detected_images (3)](https://github.com/user-attachments/assets/47281aee-e7e3-4ef6-aff9-04ade35f6367)

<img width="1920" height="1020" alt="image" src="https://github.com/user-attachments/assets/1c304e23-8255-41a6-b4c0-4337269bf645" />

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/youngshayan/drone-detector.git
cd drone-detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Requirements include:

* ultralytics
* torch
* torchvision
* opencv-python
* pillow

---

## 🚀 Usage

### 1. Offline Detection

Run detection on an image or video:

```bash
python "Offline Detector.py"
```

### 2. Real-Time Detection

Run detection directly from webcam or external camera:

```bash
python "RealTime Detector.py"
```


---

## 🧠 Model Training & Fine-Tuning

* Base model: **YOLOv8n (Ultralytics)**
* Fine-tuned on a **custom drone dataset**
* Training included:

  * Image augmentation
  * Transfer learning (starting from pretrained weights)
  * Evaluation with mAP, precision, and recall metrics

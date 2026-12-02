# 🔥 Real-Time Smoke and Fire Detection using YOLOv12

An AI-powered computer vision application that detects **smoke and fire** in uploaded videos using a custom-trained YOLOv12 model. The application uses Streamlit to provide an interactive interface for video analysis, detection visualization, and result downloads.

## 🚀 Live Demo

**[Launch Smoke and Fire Detection App](https://yolov12-smoke-fire-detection-84s3rhnpivuz4dx7nrfa2n.streamlit.app/)**

## 📌 Project Overview

Early detection of smoke and fire is important for reducing fire-related risks. This project uses deep learning and object detection to identify smoke and fire in video frames.

The YOLOv12 Nano model was trained on a smoke and fire detection dataset. The trained model processes uploaded videos and identifies detected objects with bounding boxes and confidence scores.

## ✨ Application Features

- Upload videos in MP4, MOV, AVI, MKV, and WEBM formats.
- Detect smoke and fire in video frames.
- Display bounding boxes with confidence scores.
- Adjust the detection confidence threshold.
- Configure frame sampling and video processing settings.
- Display detection statistics and confidence timelines.
- Generate annotated videos.
- Download processed videos.

## 🧠 Model Information

| Parameter | Details |
|---|---|
| Model | YOLOv12 |
| Model variant | YOLOv12 Nano |
| Model file | best.pt |
| Task | Object Detection |
| Classes | Smoke, Fire |
| Input image size | 640 × 640 |
| Training epochs | 50 |
| Batch size | 8 |
| Training platform | Kaggle |
| GPU | NVIDIA Tesla T4 |

### Detection Classes

| Class ID | Class Name |
|---|---|
| 0 | Smoke |
| 1 | Fire |

## 📊 Model Evaluation

The trained model was evaluated on an independent test dataset.

| Metric | Test Result |
|---|---:|
| Precision | 76.1% |
| Recall | 69.2% |
| mAP@50 | 75.6% |
| mAP@50-95 | 43.4% |

### Class-wise Test Results

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Smoke | 82.7% | 77.0% | 82.9% | 50.8% |
| Fire | 69.5% | 61.4% | 68.4% | 36.0% |

## 🛠️ Technologies Used

- Python
- YOLOv12
- Ultralytics
- Deep Learning
- Computer Vision
- OpenCV
- Streamlit
- NumPy
- Pandas
- Pillow

## 📂 Project Structure

```text
yolov12-smoke-fire-detection/
│
├── app.py
├── best.pt
├── requirements.txt
├── packages.txt
├── README.md
└── .gitignore
```

## ⚙️ Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/HruthwikThota/yolov12-smoke-fire-detection.git
```

### 2. Navigate to the project folder

```bash
cd yolov12-smoke-fire-detection
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud** and connected to this GitHub repository.

**Live Application:**  
https://yolov12-smoke-fire-detection-84s3rhnpivuz4dx7nrfa2n.streamlit.app/

## ⚠️ Limitations

- Detection accuracy depends on video quality, lighting, and object visibility.
- Small or distant fire and smoke regions are harder to detect.
- The model might produce false detections or miss actual smoke and fire.
- The application is an educational project and is not a certified fire alarm or safety system.

## 🔮 Future Improvements

- Add real-time webcam detection.
- Improve detection accuracy through additional training.
- Optimize inference speed.
- Explore deployment on edge devices.
- Add real-time alert notifications.

## 👨‍💻 Author

**Hruthwik Thota**

[GitHub Profile](https://github.com/HruthwikThota)

---

⭐ If you find this project useful, consider giving the repository a star.

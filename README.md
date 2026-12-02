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

---

# 📚 Project Technical Documentation and Interview Preparation

This section documents the complete development process, technical decisions, implementation workflow, and deployment architecture of the Real-Time Smoke and Fire Detection using YOLOv12 project.

It serves as a reference for understanding how the project works internally and explaining the implementation during technical interviews.

## 1. Project Development Workflow

The project was developed in four major stages.

1. Dataset preparation and preprocessing using Kaggle.
2. YOLOv12 model training and evaluation.
3. Model checkpoint backup and storage.
4. Streamlit application development and deployment.

### Overall Architecture

```text
              KAGGLE
                 |
                 v
        Smoke and Fire Dataset
                 |
                 v
        Dataset Preparation
        Annotation Cleaning
        Data Validation
                 |
                 v
          YOLOv12n Training
                 |
                 v
          Trained Weights
             best.pt
             last.pt
                 |
          +------+------+
          |             |
          v             v
     Hugging Face    GitHub
     Checkpoint      best.pt
     Backup              |
                         v
                  Streamlit Cloud
                         |
                         v
                   Video Upload
                         |
                         v
                    OpenCV
                  Frame Extraction
                         |
                         v
                     YOLOv12
                   Object Detection
                         |
                         v
                Smoke and Fire Results
                         |
                         v
                Annotated Video Output
```

## 2. Dataset Collection and Preparation

**Dataset:** Smoke and Fire Detection YOLO Dataset

**Source:** Kaggle

Dataset structure:

```text
Smoke_Fire_Dataset/
│
├── data.yaml
│
└── data/
    ├── train/
    │   ├── images/
    │   └── labels/
    │
    ├── val/
    │   ├── images/
    │   └── labels/
    │
    └── test/
        ├── images/
        └── labels/
```

### Dataset classes

| Class ID | Class |
|---|---|
| 0 | Smoke |
| 1 | Fire |

### Dataset split

| Split | Images |
|---|---:|
| Training | 14,122 |
| Validation | 3,099 |
| Testing | 4,306 |

### Annotation format

The dataset uses YOLO object detection annotation format.

Each object annotation contains five values:

```text
class_id x_center y_center width height
```

The coordinates are normalized between 0 and 1.

For example:

```text
1 0.52 0.46 0.25 0.30
```

This represents a fire object with its bounding box coordinates.

### Data cleaning

During dataset inspection, we identified annotation issues:

- Bounding boxes extending outside image boundaries.
- Invalid or zero-width and zero-height bounding boxes.
- Some annotations with dimensions greater than the normalized image range.

We cleaned the annotations by:

1. Reading image dimensions.
2. Converting normalized bounding boxes into image coordinates.
3. Clipping bounding boxes to image boundaries.
4. Removing invalid annotations.
5. Converting corrected coordinates back into normalized YOLO format.
6. Validating the cleaned annotations again.

The cleaned dataset was stored separately to preserve the original dataset.

### Cleaned annotation counts

These counts represent object instances, not image counts.

| Split | Smoke | Fire | Total |
|---|---:|---:|---:|
| Train | 7,788 | 9,631 | 17,419 |
| Validation | 1,755 | 2,176 | 3,931 |
| Test | 2,311 | 2,878 | 5,189 |

We also visualized sample images with their bounding boxes to verify annotation quality.

## 3. YOLOv12 Model Training

### Model selection

We selected YOLOv12 Nano (`yolo12n.pt`) for object detection.

YOLO stands for You Only Look Once.

It is an object detection architecture that predicts object classes and bounding box locations in an image.

The Nano variant provides a relatively lightweight model suitable for this application.

### Training configuration

| Parameter | Value |
|---|---|
| Model | YOLOv12n |
| Pretrained weights | yolo12n.pt |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 8 |
| Workers | 2 |
| GPU | NVIDIA Tesla T4 |
| Device | GPU 0 |
| Patience | 50 |
| Training platform | Kaggle |

### What happens during training?

1. The training images and corresponding YOLO labels are loaded.
2. Images are resized to the configured input size.
3. The model processes the images and predicts bounding boxes and classes.
4. Predicted boxes are compared against ground-truth annotations.
5. The training process calculates detection losses.
6. Backpropagation calculates gradients.
7. The optimizer updates model weights.
8. This process repeats across batches and epochs.
9. Validation evaluates model performance during training.
10. The best-performing checkpoint is saved as `best.pt`.

### Training losses

YOLO uses three important loss components:

- **Box Loss:** Measures bounding box localization errors.
- **Classification Loss:** Measures errors in predicted object classes.
- **DFL Loss:** Distribution Focal Loss, which helps improve bounding box localization.

We monitored training and validation losses to understand model learning and generalization.

## 4. Model Checkpoints and Hugging Face

During training, we implemented automatic checkpoint backups.

We created a private Hugging Face model repository:

**Repository:** `funny007/yolov12-smoke-fire-detection`

Repository structure:

```text
yolov12-smoke-fire-detection/
│
└── checkpoints/
    ├── best.pt
    └── last.pt
```

### Difference between the checkpoints

| Checkpoint | Purpose |
|---|---|
| best.pt | Model weights from the best validation performance |
| last.pt | Model weights from the latest training epoch |

We used a YOLO training callback to upload both checkpoints after model-saving events.

The callback used the Hugging Face Hub API.

Authentication was handled through a Kaggle Secret named `HF_TOKEN`.

This helped protect our trained weights against Kaggle session resets.

### Important deployment decision

Although both checkpoints were backed up to Hugging Face, we did not integrate Hugging Face model downloading into the final Streamlit application.

Instead, we downloaded `best.pt` to our local computer and uploaded it directly to GitHub.

The deployed application therefore loads the model from its own GitHub project directory.

This was a simpler deployment approach for this version of the project.

## 5. Model Evaluation

After training, we loaded the best checkpoint and evaluated it on the independent test split.

The evaluation used the test dataset rather than relying only on training or validation performance.

### Overall test results

| Metric | Result |
|---|---:|
| Precision | 76.1% |
| Recall | 69.2% |
| mAP@50 | 75.6% |
| mAP@50-95 | 43.4% |

### Class-wise test results

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Smoke | 82.7% | 77.0%

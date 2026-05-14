# NEUROSIGHT
## A Web-Based Deep Learning System for Diabetic Retinopathy Detection

A final year BCA project that uses deep learning to automatically detect 
and classify Diabetic Retinopathy from retinal fundus photographs into 
five severity levels.

---

## Project Overview

NEUROSIGHT uses EfficientNetB0 transfer learning trained on the APTOS 2019 
dataset to classify retinal images into:
- No Diabetic Retinopathy
- Mild Diabetic Retinopathy
- Moderate Diabetic Retinopathy
- Severe Diabetic Retinopathy
- Proliferative Diabetic Retinopathy

---

## Tech Stack

- Python 3.10
- TensorFlow 2.13.0
- EfficientNetB0 (Transfer Learning)
- Flask (Web Framework)
- OpenCV (Image Validation)
- HTML, CSS, JavaScript (Frontend)
- APTOS 2019 Dataset

---

## Project Structure
NEUROSIGHT/
├── app.py                  # Flask web application
├── train_model.py          # Model training script
├── prepare_dataset.py      # Dataset preparation
├── preprocess_images.py    # CLAHE preprocessing
├── evaluate_model.py       # Model evaluation
├── templates/              # HTML pages
│   ├── index.html          # Landing page
│   ├── predict.html        # Prediction page
│   ├── compare.html        # Visual comparison
│   └── blog.html           # Research page
├── static/
│   ├── css/style.css       # Stylesheet
│   ├── js/main.js          # JavaScript
│   └── uploads/            # Temporary upload storage
├── model/
│   └── class_indices.json  # Class mapping file
└── requirements.txt        # Python dependencies

---

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/NEUROSIGHT.git
cd NEUROSIGHT
```

### 2. Create conda environment
```bash
conda create -n dr_project python=3.10 -y
conda activate dr_project
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download APTOS 2019 from Kaggle:
https://www.kaggle.com/competitions/aptos2019-blindness-detection/data

### 5. Prepare and preprocess dataset
```bash
python prepare_dataset.py
python preprocess_images.py
```

### 6. Train the model
```bash
python train_model.py
```

### 7. Run the application
```bash
python app.py
```

Open browser at: http://localhost:5001

---

## Results

| Metric | Value |
|---|---|
| Overall Accuracy | 71.49% |
| Weighted Precision | 0.7312 |
| Weighted Recall | 0.7149 |
| Weighted F1 Score | 0.7089 |

---

## Developer

**Vishwa Deepak Kumar**
BCA VI Semester
CCET, IPS, University of Allahabad

- Instagram: [@vishwa_deepak_kumar](https://www.instagram.com/vishwa_deepak_kumar)
- LinkedIn: [Vishwa Deepak Kumar](https://www.linkedin.com/in/vishwa-deepak-kumar-0a47a42b9)

---

## Disclaimer

This tool is developed for educational and research purposes only. 
It is not a substitute for professional medical diagnosis.
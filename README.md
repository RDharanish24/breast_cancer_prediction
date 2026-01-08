# Breast Cancer Classification using PyTorch

This project implements a **binary classification neural network** using **PyTorch** to predict whether a tumor is **malignant or benign** based on medical features from the Breast Cancer Wisconsin dataset.

---

## 📌 Project Overview

Breast cancer diagnosis is a critical medical task.  
This project uses a **feedforward neural network** trained on standardized data to classify tumors.

- Framework: **PyTorch**
- Dataset: **Breast Cancer Wisconsin (Diagnostic)**
- Problem Type: **Binary Classification**
- Output:
  - `0` → Malignant
  - `1` → Benign

---

## 📂 Dataset

- **Source:** `sklearn.datasets.load_breast_cancer`
- **Samples:** 569
- **Features:** 30 numeric features
- **Target Classes:** 2

The dataset is automatically loaded from `scikit-learn`, so **no manual download is required**.

---

## 🧾 Feature Description

The dataset contains measurements such as:
- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal dimension

(All features are numeric and continuous)

---

## ⚙️ Technologies Used

- Python
- PyTorch
- NumPy
- Scikit-learn

---

## 📦 Requirements



Install dependencies using:
```bash
pip install -r requirements.txt
```

### 🚀 How to Run the Project
```
python breast_cancer_pytorch.py
```
#### The script will:

Load the dataset

Standardize features

Train a neural network

Evaluate accuracy on training and test data

Use GPU if available

### 🧠 Model Architecture

Input Layer (30 features)

        ↓

Fully Connected Layer (64 neurons)

        ↓
ReLU Activation

        ↓
Fully Connected Layer (1 neuron)

        ↓

Sigmoid Activation



Loss Function: Binary Cross Entropy (BCELoss)

Optimizer: Adam

Learning Rate: 0.01

Epochs: 50

### 📊 Model Performance
Training Accuracy: ~98%

Testing Accuracy: ~96–97%

(Accuracy may vary slightly depending on random initialization and hardware)

### 💻 Device Support
The model automatically selects:

GPU (CUDA) if available

Otherwise, CPU

```
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
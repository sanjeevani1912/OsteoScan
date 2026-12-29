# OsteoScan: AI-Powered Bone Fracture Detection 🦴

OsteoScan is an advanced medical imaging assistant designed to detect bone fractures from X-ray images using a **Hybrid CNN-RNN architecture**. By combining the visual feature extraction capabilities of **ResNet-18** with the spatial relationship analysis of **LSTM**, OsteoScan provides high-precision diagnostic support.

## 🚀 Key Features

- **Hybrid Deep Learning:** ResNet-18 (CNN) + LSTM (RNN) for superior structural analysis.
- **High Performance:** Achieved **97.2% overall accuracy** and **99.1% recall** for fracture detection.
- **Professional Dashboard:** Interactive Streamlit-based UI with real-time analysis.
- **Automated Reporting:** Generates downloadable clinical analysis reports.
- **Confidence Visualization:** Provides probability distributions for transparent decision-making.

## 📸 App Walkthrough

| Main Dashboard | Detection Result (Normal) | Detection Result (Fracture) |
| :---: | :---: | :---: |
| ![Dashboard](shot1.png) | ![Normal](shot2.png) | ![Fracture](shot3.png) |

## 🏗️ Architecture Overview

The model utilizes a two-stage processing pipeline:
1.  **Feature Extraction (CNN):** A modified ResNet-18 backbone extracts complex visual features from grayscale X-ray inputs.
2.  **Spatial Analysis (RNN):** A multi-layer LSTM processes the extracted features as a sequence to capture spatial anomalies and fracture patterns that traditional CNNs might miss.

## 📊 Performance Results

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)
- **Recall (Fracture):** 99.1% (Critical for medical diagnosis to avoid missing fractures)
- **Precision:** 95.1%
- **Overall Accuracy:** 97.2%

### Training History
![Training History](training_history.png)
- The model shows stable convergence with consistent validation accuracy over 10 epochs.

## 🛠️ Installation & Usage

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Sanjeevani1912/OsteoScan.git
    cd OsteoScan
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

## 📦 Dependencies

- `Python 3.8+`
- `PyTorch`
- `Torchvision`
- `Streamlit`
- `Pillow`

## ⚖️ Disclaimer

This tool is for **educational and research purposes only**. It is designed to assist in medical imaging analysis and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified radiologist or healthcare provider.

---
*Developed using Advanced Deep Learning*

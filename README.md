# WasteWiseAI ♻️
### AI-Based Waste Classification System | SDG 12

WasteWiseAI is an AI-powered waste classification application that uses Deep Learning to identify different types of waste from uploaded images. It aims to encourage responsible waste management and support **United Nations Sustainable Development Goal 12 – Responsible Consumption and Production**.

## 🌍 About the Project

Improper waste segregation makes recycling and waste management difficult. WasteWiseAI provides a simple way to identify waste categories using image classification, helping users understand how waste can be sorted more effectively.

## 🎯 Project Objectives

- Promote responsible waste disposal.
- Support waste segregation and recycling awareness.
- Use Artificial Intelligence to classify waste images.
- Encourage sustainable consumption and production practices.

## ✨ Features

- Upload an image of waste for classification.
- Predict the waste category using a trained deep learning model.
- Display the prediction confidence score.
- Provide disposal guidance for identified waste.
- Simple and user-friendly Streamlit interface.

## 🗂️ Waste Categories

The model classifies waste into six categories:

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image processing and ResNet18 |
| ResNet18 | Image classification model |
| Streamlit | Web application interface |
| Pillow (PIL) | Image handling |
| NumPy | Numerical operations |

## 🧠 Model Training and Performance

The project uses transfer learning with a pretrained ResNet18 architecture.

**Dataset information:**
- Total images: 2,527
- Training images: 2,019
- Validation images: 252
- Testing images: 256

**Model results:**
- Best validation accuracy: 93.25%
- Final test accuracy: 87.89%

The model was evaluated on a separate test dataset. Performance on external real-world images can vary, so further improvements are needed to improve generalization.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Aachal03805/WasteWiseAI.git
```

### 2. Open the project folder

```bash
cd WasteWiseAI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

**Note:** The trained model is included in the `models` folder. The original training dataset is not included in this repository.

## 📁 Project Structure

```text
WasteWiseAI/
│
├── assets/
├── models/
│   └── waste_classifier.pth
│
├── app.py
├── classifier.py
├── train_model.py
├── requirements.txt
└── .gitignore
```

## 🚀 Future Scope

- Improve classification accuracy using larger and more diverse datasets.
- Add more waste categories, including organic and electronic waste.
- Improve performance on real-world images and different backgrounds.
- Develop a mobile-friendly application.
- Explore real-time waste detection using a camera.
- Add multilingual waste disposal guidance.

## 🎓 Project Information

**Project Name:** WasteWiseAI  
**Domain:** Artificial Intelligence and Deep Learning  
**SDG:** Goal 12 – Responsible Consumption and Production  
**Developed by:** Aachal Bagade  
**Program:** Lenovo LEAP AI Internship – Final Project

## 📌 Repository

[GitHub – WasteWiseAI](https://github.com/Aachal03805/WasteWiseAI)

---

*WasteWiseAI – Using AI to encourage smarter waste segregation and a more sustainable future.*

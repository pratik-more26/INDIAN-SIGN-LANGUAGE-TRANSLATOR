# 🧠 Indian Sign Language Translator

This project detects Indian Sign Language gestures in real-time using your webcam and translates them into text.

## ⚙️ Tech Stack
- Python
- OpenCV
- TensorFlow / Keras
- CustomTkinter (GUI)
- NumPy, Pillow

## 🎯 Features
- Real-time gesture recognition
- Detects signs: **A**, **B**, **C**, **Friend**, **Help**
- GUI-based display for CHAR, WORDS, and PROB
- Reset button to clear text
- Easy to extend for A–Z signs

## 📸 How It Works
1. Webcam captures live video.
2. The Region of Interest (ROI) extracts your hand gesture.
3. Image is preprocessed (grayscale + Canny edges).
4. CNN model predicts the gesture.
5. Result is displayed in the GUI window.

## 🧩 Model
- `Model/languagedetectionmodel224x224.json` → Model structure
- `Model/languagedetectionmodel224x224.h5` → Trained weights

## 🚀 How to Run
```bash
pip install -r requirements.txt
python DetectionGui.py

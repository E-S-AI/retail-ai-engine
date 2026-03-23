# 🛒 Retail AI Engine v6.3 – Employee Filter Edition

An advanced AI-powered retail analytics system that tracks customers, analyzes behavior, and filters out employees using computer vision and deep learning.

---

## 🚀 Features

- 👤 Customer Detection & Tracking (YOLOv8 + DeepSort)
- 🧠 Face Recognition & Re-Identification (InsightFace)
- 🛍️ Purchase Detection (Checkout Zone Monitoring)
- 📊 Customer Analytics (Visits, Age, Gender)
- ⏱️ Session Duration Tracking
- 🛡️ Automatic Employee Filtering (based on presence time)
- 📁 CSV Reports Generation (Business + Technical)

---

## 🧠 How It Works

1. Detect people using YOLOv8
2. Track individuals using DeepSort
3. Extract and analyze faces using InsightFace
4. Match identities using cosine similarity
5. Monitor checkout zone for purchase behavior
6. Track time spent in store
7. Filter employees based on long-duration presence
8. Generate final reports

---

## 🏗️ Tech Stack

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- DeepSort
- InsightFace
- Scikit-learn
- Pandas / NumPy

---

## 📂 Project Structure
retail-ai-engine/
│
├── retail_ai_engine.py
├── requirements.txt
├── README.md
└── outputs/
├── report_business.csv
├── report_technical_accuracy.csv
└── output_video.mp4


---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/retail-ai-engine.git
cd retail-ai-engine

pip install -r requirements.txt

▶️ Usage
Place your video file in the project directory
Update this line in code:
VIDEO_PATH = "your_video.mp4"
Run the script:
python retail_ai_engine.py


---
📊 Outputs
📁 Business Report
Customer ID
Visits count
Gender & Age
Purchase status
Time spent in store
⚙️ Technical Report
Total detections
Face recognition accuracy
Re-identification stats
Processing time

---
🛡️ Employee Filtering Logic

Any person staying longer than a defined threshold (default: 3 hours) is considered an employee and excluded from reports.

---

🔧 Configuration

You can tune the system from the config section:

Detection confidence
Face matching threshold
Processing speed
Checkout zone coordinates

---

⚠️ Notes
GPU recommended for best performance
Large videos may require high RAM
Face recognition accuracy depends on camera quality

---

📌 Future Improvements
Real-time dashboard (Streamlit / React)
API deployment (FastAPI)
Multi-camera support
Cloud integration (AWS / GCP)

---

👨‍💻 Author

Eyaiss Shakantana
AI Engineer 

---

⭐ Support

If you like this project, give it a ⭐ on GitHub!

---

# 📦 requirements.txt

```txt
ultralytics>=8.0.0
deep-sort-realtime>=1.3.0
insightface>=0.7.3
onnxruntime-gpu>=1.15.0
opencv-python>=4.8.0
numpy>=1.23.0
pandas>=1.5.0
scikit-learn>=1.2.0


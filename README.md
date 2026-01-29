# Face Authentication Attendance System (LBPH)

A real-time **Face Authentication–based Attendance System** built using **Python and OpenCV (LBPH Face Recognizer)**.
This project was developed as part of an **AI/ML Intern Assignment** and is designed to be **simple, explainable, and practical**, just like a real intern-level industry project.

---

## 📌 Features

* 👤 Face Registration using live camera
* 🧠 Face Recognition using **LBPH (Local Binary Pattern Histogram)**
* ⏰ Attendance marking

  * Punch In
  * Punch Out
* 📷 Works with real-time webcam input
* 🌗 Robust to moderate lighting variations
* 🛡️ Basic system design support for spoof prevention
* 📄 CSV-based attendance storage (simple & readable)

---

## 🧑‍💻 Tech Stack

* **Language:** Python 3.10+
* **Libraries:**

  * OpenCV (opencv-contrib-python)
  * NumPy
  * Pandas
  * Pickle

---

## 📂 Project Structure

```
Face Attendance/
│
├── attendance/
│   └── attendance.csv
│
├── data/
│   ├── registered_faces/
│   │   └── Kamal/
│   │       ├── 1.jpg
│   │       ├── 2.jpg
│   │       └── ...
│   ├── lbph_model.yml
│   └── labels.pkl
│
├── src/
│   ├── register_face.py
│   ├── train_model.py
│   ├── recognize_face.py
│   ├── attendance.py
│   ├── spoof_check.py
│   └── utils.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1️⃣ Create Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ Make sure `opencv-contrib-python` is installed. LBPH is part of the contrib module.

---

## ▶️ How to Run the Project

From the project root directory:

```bash
python main.py
```

You will see a menu:

```
1. Register New Face
2. Punch In
3. Punch Out
4. Exit
```

---

## 🧪 Project Workflow

### 1️⃣ Face Registration

* User enters name
* System captures ~20 face images
* Images are stored in grayscale format

### 2️⃣ Model Training

* Faces are assigned numeric labels
* LBPH model is trained on registered images
* Outputs:

  * `lbph_model.yml` → trained model
  * `labels.pkl` → label-to-name mapping

### 3️⃣ Face Recognition

* Live webcam feed
* Haar Cascade for face detection
* LBPH predicts label and confidence
* Confidence threshold decides known / unknown face

### 4️⃣ Attendance Marking

* Punch-in allowed once per day
* Punch-out allowed only after punch-in
* Attendance saved in CSV format

---

## 🧠 Model & Approach

* **Algorithm:** LBPH Face Recognizer
* **Reason for Choice:**

  * Works well with small datasets
  * Fast on CPU
  * Robust to lighting changes
  * Easy to explain and implement

LBPH converts face images into local binary patterns and compares histograms to recognize faces.

---

## 🎯 Accuracy Expectations

* ~90–95% accuracy in controlled lighting
* Accuracy may reduce in:

  * Very low light
  * Extreme face angles
  * Occlusions (mask, cap)

---

## ⚠️ Known Limitations

* Cannot reliably detect spoof attacks using printed photos
* Identical twins may be misclassified
* Assumes one attendance entry per user per day

---

## 🛡️ Spoof Prevention (Basic)

A separate module (`spoof_check.py`) is included for future improvements such as:

* Eye blink detection
* Head movement detection

For this version, the system focuses on face authentication and confidence-based rejection.

---

## 📄 Attendance File Format

```
Name,Date,Punch_In,Punch_Out
Kamal,2026-01-29,09:45:10,18:12:30
```

---

## 🚀 Future Improvements

* Add real-time blink detection
* Store attendance in a database
* Support multiple shifts per day
* Add GUI interface

---

## 👤 Author

**Kamal Yadav**

---

## ✅ Conclusion

This project demonstrates a **complete end-to-end face authentication attendance system** using classical computer vision techniques. It emphasizes **practical implementation, system reliability, and understanding of ML limitations**, aligning well with real-world internship expectations.

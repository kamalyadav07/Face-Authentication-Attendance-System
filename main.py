from src.register_face import register_face
from src.recognize_face import recognize_face
from src.attendance import punch_in, punch_out

import cv2
import pickle

MODEL_PATH = "data/lbph_model.yml"
LABELS_PATH = "data/labels.pkl"

def recognize_and_mark(action="in"):
    """
    action = 'in'  -> punch in
    action = 'out' -> punch out
    """

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH, "rb") as f:
        label_map = pickle.load(f)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    print("[INFO] Look at the camera. Press 'q' to cancel.")

    recognized_name = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)

            if confidence < 70:
                recognized_name = label_map.get(label)
                text = f"{recognized_name} ({int(confidence)})"
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Verification", frame)

        if recognized_name is not None:
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if recognized_name:
        if action == "in":
            punch_in(recognized_name)
        else:
            punch_out(recognized_name)
    else:
        print("[INFO] Face not recognized. Attendance not marked.")


def main():
    while True:
        print("\n====== Face Attendance System ======")
        print("1. Register New Face")
        print("2. Punch In")
        print("3. Punch Out")
        print("4. Exit")

        choice = input("Enter choice: ").strip()

        if choice == "1":
            register_face()

        elif choice == "2":
            recognize_and_mark(action="in")

        elif choice == "3":
            recognize_and_mark(action="out")

        elif choice == "4":
            print("Exiting system...")
            break

        else:
            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()

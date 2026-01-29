import cv2
import os

# Haar Cascade for face detection
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Base directory to store registered faces
DATASET_DIR = "data/registered_faces"

def register_face():
    name = input("Enter user name: ").strip()

    if name == "":
        print("Name cannot be empty")
        return

    user_dir = os.path.join(DATASET_DIR, name)

    # Create directory if not exists
    if not os.path.exists(user_dir):
        os.makedirs(user_dir)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera not accessible")
        return

    print("[INFO] Look at the camera. Capturing images...")
    print("[INFO] Press 'q' to quit early")

    img_count = 0
    MAX_IMAGES = 20

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))

            img_count += 1
            img_path = os.path.join(user_dir, f"{img_count}.jpg")
            cv2.imwrite(img_path, face_roi)

            # Draw rectangle and count
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Image: {img_count}/{MAX_IMAGES}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow("Register Face", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        if img_count >= MAX_IMAGES:
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"[SUCCESS] {img_count} images saved for user '{name}'")

if __name__ == "__main__":
    register_face()

import cv2
import os
import numpy as np
import pickle

# Path where face images are stored
DATASET_DIR = "data/registered_faces"

# Paths to save trained model and labels
MODEL_PATH = "data/lbph_model.yml"
LABELS_PATH = "data/labels.pkl"

def train_lbph_model():
    faces = []
    labels = []

    label_map = {}
    current_label = 0

    # Loop through each user folder
    for user_name in os.listdir(DATASET_DIR):
        user_path = os.path.join(DATASET_DIR, user_name)

        if not os.path.isdir(user_path):
            continue

        # Assign a numeric label to each user
        label_map[current_label] = user_name
        print(f"[INFO] Assigning label {current_label} to {user_name}")

        for img_name in os.listdir(user_path):
            img_path = os.path.join(user_path, img_name)

            if img_path.endswith(".jpg"):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                faces.append(img)
                labels.append(current_label)

        current_label += 1

    if len(faces) == 0:
        print("No training data found")
        return

    faces = np.array(faces)
    labels = np.array(labels)

    # Create LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )

    print("[INFO] Training LBPH model...")
    recognizer.train(faces, labels)

    # Save trained model
    recognizer.save(MODEL_PATH)

    # Save label mapping
    with open(LABELS_PATH, "wb") as f:
        pickle.dump(label_map, f)

    print("[SUCCESS] Model trained and saved successfully")
    print(f"[INFO] Model saved at: {MODEL_PATH}")
    print(f"[INFO] Labels saved at: {LABELS_PATH}")

if __name__ == "__main__":
    train_lbph_model()

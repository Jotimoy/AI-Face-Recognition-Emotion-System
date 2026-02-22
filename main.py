import cv2
import numpy as np
from deepface import DeepFace
import os
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Known Faces
# -----------------------------
known_embeddings = []
known_names = []

print("Loading known faces...")

for file in os.listdir("known_faces"):
    if file.endswith(".jpg") or file.endswith(".png"):
        path = os.path.join("known_faces", file)

        embedding = DeepFace.represent(
            img_path=path,
            model_name="Facenet",
            enforce_detection=False
        )[0]["embedding"]

        known_embeddings.append(embedding)
        known_names.append(os.path.splitext(file)[0])

print("Known faces loaded!")

# -----------------------------
# Start Camera
# -----------------------------
cap = cv2.VideoCapture(0)

print("Camera started... Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        faces = DeepFace.extract_faces(frame, enforce_detection=False)

        for face in faces:
            area = face["facial_area"]

            x = area["x"]
            y = area["y"]
            w = area["w"]
            h = area["h"]

            face_img = frame[y:y+h, x:x+w]

            # -----------------------------
            # FACE RECOGNITION
            # -----------------------------
            embedding = DeepFace.represent(
                img_path=face_img,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            name = "Unknown"

            if known_embeddings:
                similarities = cosine_similarity(
                    [embedding], known_embeddings
                )[0]

                best_match_index = np.argmax(similarities)
                best_score = similarities[best_match_index]

                if best_score > 0.6:
                    name = known_names[best_match_index]

            # -----------------------------
            # EMOTION DETECTION
            # -----------------------------
            emotion_result = DeepFace.analyze(
                img_path=face_img,
                actions=["emotion"],
                enforce_detection=False
            )

            emotion = emotion_result[0]["dominant_emotion"]

            # -----------------------------
            # DRAW RESULT
            # -----------------------------
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.putText(frame,
                        f"{name} - {emotion}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Face Recognition + Emotion", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
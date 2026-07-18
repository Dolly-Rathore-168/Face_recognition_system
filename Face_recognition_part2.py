import cv2
import numpy as np
from os import listdir
from os.path import isfile, join

# ---------------- Load training data ----------------
data_path = 'C:/ML_project/faces/'
onlyfiles = [f for f in listdir(data_path) if isfile(join(data_path, f))]

if len(onlyfiles) == 0:
    raise FileNotFoundError(f"No training images found in {data_path}")

Training_Data, Labels = [], []

for i, file in enumerate(onlyfiles):
    image_path = join(data_path, file)
    images = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if images is None:
        print(f"Warning: could not read {image_path}, skipping")
        continue

    Training_Data.append(np.asarray(images, dtype=np.uint8))
    Labels.append(i)

Labels = np.asarray(Labels, dtype=np.int32)

model = cv2.face.LBPHFaceRecognizer_create()
model.train(np.asarray(Training_Data), np.asarray(Labels))

print("Model Trained!!!!!")

# ---------------- Face detector ----------------
face_classifier = cv2.CascadeClassifier(
    "C:/Python/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml"
)


def face_detector(img, size=0.5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return img, None

    # Use the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
    roi = img[y:y + h, x:x + w]
    roi = cv2.resize(roi, (200, 200))

    return img, roi


# ---------------- Main loop ----------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    image, face = face_detector(frame)

    if face is not None:
        try:
            face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            result = model.predict(face_gray)

            if result[1] < 500:
                confidence = int(100 * (1 - (result[1]) / 300))
            else:
                confidence = 0

            if confidence > 75:
                display_string = f"{confidence}% confidence it is user"
                cv2.putText(image, display_string, (100, 120),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (250, 120, 255), 2)
                cv2.putText(image, "UNLOCKED", (250, 450),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(image, "LOCKED", (250, 450),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)

        except Exception as e:
            print(f"Recognition error: {e}")
            cv2.putText(image, "Error processing face", (250, 450),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.putText(image, "Face Not Found", (250, 450),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Face Cropper", image)

    if cv2.waitKey(1) & 0xFF == 13:
        break

cap.release()
cv2.destroyAllWindows()
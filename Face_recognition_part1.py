# -----------------------------
# Face Sample Collection Program
# -----------------------------

import cv2
import os

# Load Haar Cascade from OpenCV installation
face_classifier = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Check if the classifier loaded correctly
if face_classifier.empty():
    raise FileNotFoundError(
        "Could not load haarcascade_frontalface_default.xml"
    )

# Create a 'faces' folder in the same directory as this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(BASE_DIR, "faces")
os.makedirs(output_dir, exist_ok=True)

print("Images will be saved in:")
print(output_dir)


def face_extractor(img):
    """Detect the largest face and return the cropped face."""

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        return None

    # Select the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    return img[y:y+h, x:x+w]


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise Exception("Could not open webcam.")

count = 0

print("Press ENTER to stop collecting images.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read from webcam.")
        break

    face = face_extractor(frame)

    if face is not None:

        count += 1

        face = cv2.resize(face, (200, 200))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        filename = os.path.join(output_dir, f"user{count}.jpg")

        cv2.imwrite(filename, face)

        display = face.copy()

        cv2.putText(
            display,
            f"Image {count}/100",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Face Cropper", display)

    else:

        cv2.imshow("Face Cropper", frame)

    # Stop after 100 images or when ENTER is pressed
    key = cv2.waitKey(1)

    if key == 13 or count >= 100:
        break

cap.release()
cv2.destroyAllWindows()

print("\nCollecting samples completed!")
print(f"Total Images Saved: {count}")
print(f"Saved in: {output_dir}")
import numpy as np
import cv2

# Load Haar Cascade for human faces
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Load the image
image = cv2.imread(r"C:\Users\Sanket kshirsagar\OneDrive\Desktop\Training\happy\Happy-Guy.jpg")

# Check if image loaded properly
if image is None:
    print("Error: Image not found or cannot be loaded!")
    exit()

# Resize for consistency
image = cv2.resize(image, (800, 800))

# Convert to grayscale and enhance contrast
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.equalizeHist(gray)

# Detect faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(80, 80)
)

# Draw rectangles around detected faces
if len(faces) == 0:
    print("No faces found!")
else:
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Display result
    cv2.imshow("Face Detection", image)
    cv2.waitKey(0)

cv2.destroyAllWindows()

import cv2
import numpy as np

# Use built-in OpenCV cascades (no download needed)
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

img = cv2.imread(r"C:\Users\Sanket kshirsagar\OneDrive\Desktop\Training\happy\Happy-Guy.jpg")

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_classifier.detectMultiScale(gray, 1.1, 6, minSize=(60, 60))

if len(faces) == 0:
    print("No faces detected.")
else:
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (127, 0, 255), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]

        eyes = eye_classifier.detectMultiScale(roi_gray, 1.1, 8, minSize=(20, 20))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 2)

cv2.imshow('Face & Eye Detection', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
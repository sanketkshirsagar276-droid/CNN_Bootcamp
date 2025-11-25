             import cv2

# ---- 1. Set Your Video Path ----
video_path = r"C:\Users\Sanket kshirsagar\OneDrive\Desktop\OpenCV\Open_cv_proj\video frame\los_angeles.mp4"

# ---- 2. Try to Open Video ----
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Unable to open video. Check your video path!")
    print("Path used:", video_path)
    exit()

print("✅ Video opened successfully")

# ---- 3. Read Video Frame-by-Frame ----
while True:
    ret, frame = cap.read()

    # If frame read fails → video ended or path wrong
    if not ret:
        print("❌ No frame received. Video ended or cannot read frame!")
        break

    cv2.imshow("Video", frame)

    key = cv2.waitKey(25)  # 25 ms → ~40 FPS
    if key == 27:  # Press ESC to exit
        print("🚪 Exiting video...")
        break

# ---- 4. Cleanup ----
cap.release()
cv2.destroyAllWindows()
                 
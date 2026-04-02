import cv2
from ultralytics import YOLO
import os

# Load YOLO model (first time downloads the weights)
print("Loading YOLO model...")
model = YOLO('yolov8n.pt')  # 'n' for nano (fast, good for testing)

# Choose one of your videos (change the filename to any of the ones you have)
video_file = "normal highway video 4.mp4"   # or any other
video_path = os.path.join("data", "train", video_file)

print(f"Opening video: {video_path}")
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Error: Could not open {video_path}")
    exit()

print("Processing video. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.5)
    # Draw boxes on frame
    annotated = results[0].plot()

    cv2.imshow("Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done.")
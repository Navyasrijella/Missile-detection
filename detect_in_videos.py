import os
import cv2
from ultralytics import YOLO

# Paths
model_path = 'yolov8n.pt'  # Or use your custom model like 'best.pt'
input_folder = 'missile_videos'

# Load model
model = YOLO(model_path)

# Get list of videos
video_files = [f for f in os.listdir(input_folder) if f.endswith(('.mp4', '.avi', '.mov'))]

for video_file in video_files:
    print(f"\n🎥 Now playing: {video_file}")
    cap = cv2.VideoCapture(os.path.join(input_folder, video_file))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        # Annotate frame
        annotated_frame = frame.copy()
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 140, 255), 2)  # Orange box

            label = "missile"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            text_x = x1
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            cv2.putText(annotated_frame, label, (text_x, text_y), font, font_scale, (0, 140, 255), thickness)

        # Show frame
        cv2.imshow("Missile Detection", annotated_frame)

        key = cv2.waitKey(1)
        if key == 13:  # Enter key pressed
            break
        elif key == 27:  # Esc key pressed to exit early
            cap.release()
            cv2.destroyAllWindows()
            exit()

    cap.release()

cv2.destroyAllWindows()

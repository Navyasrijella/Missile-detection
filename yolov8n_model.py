import torch
from ultralytics import YOLO
import cv2

# Load the YOLOv8n model
def detect_missiles(image_path):
    # Load the pretrained YOLOv8n model
    model = YOLO('yolov8n.pt')  # If you're using a custom-trained model, update this path.

    # Run detection on the input image
    results = model(image_path)

    return results


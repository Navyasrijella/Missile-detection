import os
from yolov8n_model import detect_missiles
import cv2
input_folder = r'C:\Users\J NAVYA SRI\Desktop\Downloads\missile_detection_project\output'




# input_folder = r'C:\Users\J NAVYA SRI\Downloads\missile_detection_project\labels\test'  # Path to the test images

output_folder = r'C:\Users\J NAVYA SRI\Downloads\missile_detection_project\output'  # Path to save the output images

# Make sure output folder exists
os.makedirs(output_folder, exist_ok=True)

# Process each image in the input folder
for image_file in os.listdir(input_folder):
    if image_file.endswith('.jpg') or image_file.endswith('.png'):
        image_path = os.path.join(input_folder, image_file)
        print(f"Processing {image_path}")

        # Run missile detection
        results = detect_missiles(image_path)

        # Loop through the results for each image
        for result in results:
            # Display the image with bounding boxes
            result.show()  # This will show the image with bounding boxes drawn

            # Optionally, save the processed image with bounding boxes
            result.save(os.path.join(output_folder, f"output_{image_file}"))

cv2.destroyAllWindows()  # Close all OpenCV windows after processing

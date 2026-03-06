# This program combines an RTSP video stream with a pre-trained
# PyTorch model for real-time object recognition.

import torch
import cv2
import os
import numpy as np
from dotenv import load_dotenv
load_dotenv()

RTSP_URL = os.environ["RTSP_URL"]

def run_rtsp_object_recognition():
    """
    Loads a pre-trained YOLOv5 model, reads a video stream from an RTSP URL,
    and performs object detection on each frame.
    """
    print("Starting RTSP object recognition...")

    # 1. Load a pre-trained YOLOv5 model from PyTorch Hub.
    # YOLOv5 is a fast and accurate object detection model.
    try:
        model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        print("YOLOv5 model loaded successfully.")
    except Exception as e:
        print(f"Error loading YOLOv5 model: {e}")
        print("Please ensure you have an internet connection to download the model.")
        return

    # 2. Set the RTSP video stream URL.
    # IMPORTANT: Replace this placeholder URL with your actual RTSP stream URL.
    # A simple example URL format might be: rtsp://username:password@ip_address:port/path
    rtsp_url = RTSP_URL
    print(f"Connecting to RTSP stream at: {rtsp_url}")
    
    # 3. Create a VideoCapture object for the RTSP stream.
    cap = cv2.VideoCapture(rtsp_url)

    # Check if the stream was opened successfully.
    if not cap.isOpened():
        print(f"Error: Could not open video stream from URL: {rtsp_url}")
        return

    # 4. Get the class names the model was trained on (e.g., COCO dataset classes).
    # This maps the class IDs to human-readable labels.
    class_names = model.names

    print("Processing video stream. Press 'q' to exit.")

    try:
        while True:
            # Read a frame from the video stream.
            ret, frame = cap.read()

            # If the frame was not read successfully, break the loop.
            if not ret:
                print("End of stream or error reading frame.")
                break

            # 5. Perform inference on the frame using the YOLOv5 model.
            # The model expects the frame in RGB format.
            results = model(frame[:, :, ::-1])  # BGR to RGB conversion

            # 6. Extract results and draw bounding boxes.
            # The 'results.pandas().xyxy[0]' gives a DataFrame of detections.
            detections = results.pandas().xyxy[0]

            for index, row in detections.iterrows():
                # Get the coordinates of the bounding box.
                x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                
                # Get the confidence and class label.
                confidence = row['confidence']
                class_id = int(row['class'])
                label = class_names[class_id]

                # Draw the bounding box on the frame.
                color = (0, 255, 0)  # Green color for the box
                thickness = 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                # Put the class label and confidence score on the frame.
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                text_color = (255, 255, 255)  # White text
                text_position = (x1, y1 - 10)
                cv2.putText(frame, f"{label} {confidence:.2f}", text_position, font, font_scale, text_color, 2)
            
            # 7. Display the resulting frame with annotations.
            cv2.imshow('RTSP Object Recognition', frame)

            # 8. Wait for a key press and exit on 'q'.
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # 9. Release the video capture and destroy all windows.
        cap.release()
        cv2.destroyAllWindows()
        print("Video stream and windows closed.")

if __name__ == "__main__":
    run_rtsp_object_recognition()


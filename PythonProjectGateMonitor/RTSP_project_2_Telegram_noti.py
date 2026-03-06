# This program combines an RTSP video stream with a locally trained
# PyTorch model for real-time image classification.
# Uses TELEGRAM Alert to notify that the gate is open

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2 #handle rtsp stream
import time
import os
import threading
import requests
from dotenv import load_dotenv
load_dotenv()

RTSP_URL = os.environ["RTSP_URL"]
BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_IDS = ["8338392600","8219166216"]

INFERENCE_INTERVAL = 5

# Function to play sound_alert twice
def telegram_alert():
    def send():
        telegram_url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

        for chat_id in CHAT_IDS:
            requests.post(
                telegram_url,
                data={
                    "chat_id": chat_id,
                    "text": "House gate was left open for too long. Please check!",
                },
            )
    threading.Thread(target=send, daemon=True).start()

# Define the same Convolutional Neural Network (CNN) class used for training.
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

def run_rtsp_object_recognition():
    #Loads a locally trained model, reads a video stream from an RTSP URL,
    #and performs image classification on each frame.
    print("Starting RTSP image classification...")

    # Load the locally trained model.
    # IMPORTANT: Ensure your 'trained_gate_model.pth' file is in the same directory as this script.
    model_path = "trained_gate_model.pth"
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found.")
        print("Please run the training script first to create this file.")
        return

    try:
        model = SimpleCNN()
        model.load_state_dict(torch.load(model_path))
        model.eval()  # Set the model to evaluation mode
        print(f"Model '{model_path}' loaded successfully.")
    except Exception as e:
        print(f"Error loading trained model: {e}")
        return

    # Define the transformations to resize and convert the frame to a tensor.
    # This must match the transformations used during training.
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])

    #Set and open the RTSP video stream URL.
    rtsp_url = RTSP_URL
    print(f"Connecting to RTSP stream at: {rtsp_url}")
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"Error: Could not open video stream from URL: {rtsp_url}")
        return

    print("Processing video stream. Press 'q' to exit.")

    try:
        status = "Unknown"
        prediction = 0.0
        last_time_stamp = 0 #last time reading the gate
        open_start_time = None
        alert_sent = False

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Stream lost. Attempting to reconnect...")
                cap.release()
                time.sleep(5)

                cap = cv2.VideoCapture(rtsp_url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                if not cap.isOpened():
                    print("Reconnection failed. Retrying...")
                    continue

                print("Reconnected successfully.")
                continue

            current_time = time.time()
            # Set the time interval between inference.
            if current_time - last_time_stamp >= INFERENCE_INTERVAL:

                # Prepare the frame for inference.
                # Convert the frame to RGB and apply the transformations.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_tensor = transform(rgb_frame).unsqueeze(0)  # Add batch dimension

                # Perform inference with the trained model.
                with torch.no_grad():
                    output = model(input_tensor)

                # The model outputs a value between 0 and 1.
                # Threshold of 0.5 is used to classify the gate as 'open' or 'closed'.
                prediction = output.item()

                if prediction > 0.5:
                    status = "Open"
                else:
                    status = "Closed"

                last_time_stamp = current_time

            # Display the classification result on the frame.
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1
            text_color = (0, 0, 255) if status == "Closed" else (0, 255, 0)
            text_position = (1200, 50)
            cv2.putText(frame, f"Gate: {status} ({prediction:.2f})", text_position, font, font_scale, text_color, 2)


            # Display the resulting frame with annotations.
            cv2.imshow('RTSP Gate Status', frame)

            # check if status is open
            # Check gate open duration logic
            if status == "Open":
                if open_start_time is None:
                    # Gate just became open
                    open_start_time = current_time
                    alert_sent = False

                # Check how long it has been open
                open_duration = current_time - open_start_time

                if open_duration >= 5 and not alert_sent:
                    telegram_alert()
                    alert_sent = True

            else:
                # Gate closed → reset everything
                open_start_time = None
                alert_sent = False

            # Wait for a key press and exit on 'q'.
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


    finally:
        # Release the video capture and destroy all windows.
        cap.release()
        cv2.destroyAllWindows()
        print("Video stream and windows closed.")

if __name__ == "__main__":
    run_rtsp_object_recognition()


import cv2

def display_rtsp_stream(rtsp_url):
    """
    Connects to and displays a video stream from an RTSP source.

    Args:
        rtsp_url (str): The URL of the RTSP stream.
    """
    # Create a VideoCapture object to connect to the RTSP stream.
    # The URL needs to be in the correct format, e.g., 'rtsp://username:password@ip_address:port/path'
    cap = cv2.VideoCapture(rtsp_url)

    # Check if the RTSP stream opened successfully.
    if not cap.isOpened():
        print(f"Error: Could not open video stream from {rtsp_url}")
        return

    print("RTSP stream opened successfully. Press 'q' to exit.")

    while True:
        # Read a new frame from the video stream.
        ret, frame = cap.read()

        # If the frame was not read correctly, the stream has likely ended.
        if not ret:
            print("Error: Could not read frame from stream. Exiting.")
            break

        # Display the resulting frame.
        cv2.imshow('RTSP Stream', frame)

        # Break the loop if the 'q' key is pressed.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the video capture object and destroy all windows.
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # --- IMPORTANT ---
    # Replace the placeholder URL below with your actual RTSP stream URL.
    # Example format: 'rtsp://username:password@ip_address:port/path'
    rtsp_stream_url = ""

    display_rtsp_stream(rtsp_stream_url)

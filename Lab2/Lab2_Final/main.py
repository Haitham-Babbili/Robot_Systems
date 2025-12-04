# Haitham Babbili
import cv2 as cv
import numpy as np
import cv2.aruco as aruco
from MyDetectionMethods import MyDetectionMethods, calculate_px_cm_ratio, detect_wanted_objects

"""
Lab 2: ArUco Markers and Object Measurement
The gole is to use live camera feed to detect ArUco marker, compute px/cm ratio the detect object in size of credit card and AAA battery objects.
First, Capture video. Second, Apply image preprocessing (Canny and binarization filters) to find contours then identify objects based on their dimensions.
At the end shows live windows with ditected objects.
"""
           

def main():
    # Open camera (0 = default).
    cap = cv.VideoCapture(0)
    if not cap.isOpened():                                                                                 # Check if the camer open 
        print("Error: Camera not accessible.")                                                             # Print this message if the camera is not open
        return
    print("Press 'q' to exit.")

    # Init ArUco (4x4_100 for smaller markers; robust).
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100) 
    aruco_params = aruco.DetectorParameters()                                                               # Abriviation for getting the parameters of Aruco markar
    detector = aruco.ArucoDetector(aruco_dict, aruco_params)                                                # Detection of ArUco markers
    detection_methods = MyDetectionMethods()                                                                # Create instance of image processing class

    while True:                                                                                             # Keep the live camera running until 'q' is pressed
        ret, frame = cap.read()                                                                             # Capture frame from camera
        if not ret:
            print("Error: Frame capture failed.")
            break
        frame = cv.resize(frame, (800, 600))                                                                 # Resize frame for faster processing and consistent display
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)                                                         # Convert the image to grayscale

        # Detect ArUco markers.
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:                                                                                   # Check if the markers exist or not
            aruco.drawDetectedMarkers(frame, corners, ids)                                                    # Draw green box on marker.
            ratio = calculate_px_cm_ratio(corners)                                                            # Compute ratio.
            if ratio:
                # Preprocess: Gaussian Blur, Binary and Canny (from Lab 1; robust for edges).
                blurred = cv.GaussianBlur(gray, (5, 5), 0)                                                    # Reduce noise.
                binary, _ = detection_methods.binarization_filter(blurred, 100)                               # Get binary image only.
                edges, contours = detection_methods.canny_filter(binary, 50, 150)                             # Apply Canny on binary
                #contours = detection_methods.canny_filter(cv.cvtColor(blurred, cv.COLOR_GRAY2BGR), 50, 150)  # Canny on blurred.
                frame_copy = frame.copy()                                                                     # Copy the original frame and use it to detect object
                detect_wanted_objects(frame_copy, contours, ratio)                                            # Pass the fram, contours and px_cm ratio to the object detection function ot measure and draw objects.
                cv.imshow("Edges", edges)                                                                     # Show edges.
                cv.imshow("Contours", frame_copy)                                                             # Show detections.
        else:
            print("No ArUco marker detected.")                                                                # Print this message if no ArUco markers were detected

        cv.imshow("Live Feed", frame)                                                                         # Main window.
        if cv.waitKey(1) & 0xFF == ord('q'):                                                                  # Exit if 'q' is pressed
            break

    cap.release()                                                                                             # Clear the memory after 'q'
    cv.destroyAllWindows()                                                                                    # Close all windows after 'q'

if __name__ == "__main__":                                                                                   # The Execution of the main
    main()

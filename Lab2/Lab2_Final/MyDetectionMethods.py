# Haitham Babbili
import cv2 as cv
import numpy as np


# Image processing class
class MyDetectionMethods:
    def __init__(self):
        pass  # Initializes class without performing any action.

    """ Filter Detection Methods """
    # Edge detection using Canny filter which identifies areas of the image with significant intensity changes.
    # Convert image/frame to gray, to reduce color channels of the image
    # Apply Canny to detect edges based on the given thresholds.
    # The values below (low threshold ) are supressed and the values higher than (high_threshold) are considered as outline. 
    # return contours.
    def canny_filter(self, image, low_thresh, high_thresh):       
        # Check if image is already grayscale
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)                                # Convert image to gray
        edges = cv.Canny(gray, low_thresh, high_thresh)                                 # Apply Canny to detect edges
        contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)  # Find contours.
        return edges, contours

    # Binary Filter is useful for detecting solid shapes.
    # Binary filter converts the image to black (0) and white (255) based on a threshold
    def binarization_filter(self, image, thresh):
        # Check if image is already grayscale
        if len(image.shape) == 2:
            gray = image
        else:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)                                # Convert to gray
        _, binary = cv.threshold(gray, thresh, 255, cv.THRESH_BINARY_INV)               # apply binary threshold
        contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE) # Find contours
        return binary, contours


# Pixel to CM Ratio Method
def calculate_px_cm_ratio(corners, marker_size_cm=7.5): # marker_size_cm can be 7 or 8, it works for both since the arocu is 75mm
    """
    Takes ArUco marker corners and known size (default 7.5 cm),
    then calculates pixel distances between corners in centimeters based on the size of an ArUco marker.
    After that, computes average size in pixels.
    Returns the pixel in the image in cm as ratio. 
    """
    # Compute px/cm ratio from ArUco marker corners.
    if corners is not None:
        # Corners: top-left, top-right, bottom-right, bottom-left.
        tl, tr, br, bl = corners[0][0]
        width_px = np.linalg.norm(tl - tr)                                              # Width in pixels.
        height_px = np.linalg.norm(tr - br)                                             # Height in pixels.
        avg_px = (width_px + height_px) / 2.0                                           # Average size.
        return marker_size_cm / avg_px                                                  # Ratio.
    return None


# Detect the Wanted Object 
def detect_wanted_objects(frame, contours, px_cm_ratio):
    """ 
    It is loops through all contours.
    Calculates object dimensions in cm using the ratio from Pixel to CM Ratio Method.
    Filters out the too small object compared to the predifiened sizes, the Credit Card (8.56x5.39 cm) and the Battary (4.45x1.05 cm)
    Checks if object matches credit card or battery size.
    Draws green box and labels on the frame.
    """

    for contour in contours:
        rect = cv.minAreaRect(contour)
        width_px, height_px = rect[1]
        if width_px < height_px:                                                    # Ensure width > height.
            width_px, height_px = height_px, width_px                               # reverce the matrix
        obj_w = width_px * px_cm_ratio                                              # Convert to cm.
        obj_h = height_px * px_cm_ratio
        if obj_w < 1 or obj_h < 1:                                                  # Skip small objects.
            continue
        label = None
        if abs(obj_w - 8.56) <= 0.5 and abs(obj_h - 5.39) <= 0.5:                   # Credit Card dimension
            label = "Credit Card"
        elif abs(obj_w - 4.45) <= 0.5 and abs(obj_h - 1.05) <= 0.5:                 # Battery dimension
            label = "AAA Battery"
        if label:
            box = cv.boxPoints(rect).astype(np.int32)
            cv.drawContours(frame, [box], 0, (0, 255, 0), 2)                        # Green box.
            x, y = box[0]
            cv.putText(frame, label, (x, y - 50), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv.putText(frame, f"W: {obj_w:.1f} cm", (x, y - 20), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv.putText(frame, f"H: {obj_h:.1f} cm", (x, y + 10), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

import cv2 as cv
import numpy as np



### Step 1: Load the Image and Perform Basic Preprocessing
# Load the color image (BGR format). 
image_path = r"C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\piece05.png"
img = cv.imread(image_path)

# Error check: Ensure image loaded successfully (e.g., file exists and readable).
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)."

# Resize the original color image for faster processing and better display.
resized_img = cv.resize(img, (800, 600))

# Convert to grayscale: Extract intensity (luminance) from BGR channels.
# Grayscale reduces to 1 channel (H, W),eliminating color noise/variations that cause false edges. 
# Essential for Canny and findContours.
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)  # Use original (unresized) for accuracy, then resize.
resized_gray = cv.resize(gray, (800, 600))             # Match dimensions for consistent processing/display.

### Step 2: Setup Interactive Trackbars for Tuning
def create_trackbars(window_name):
    cv.namedWindow(window_name, cv.WINDOW_AUTOSIZE)  # Create window for trackbars (auto-size for simplicity).
    
    # Trackbar for Canny low threshold: Suppresses weak gradients (below this = no edge).
    # Initial=100 as good starting point for moderate-contrast images and Max=500 to Covers typical gradient ranges.
    cv.createTrackbar("Canny Low", window_name, 100, 500, lambda x: None)
    
    # Trackbar for Canny high threshold: Defines strong edges (above this = definite edge).
    # Initial=200 and Max=600: Allows high values for strong boundaries.
    cv.createTrackbar("Canny High", window_name, 200, 600, lambda x: None)
    
    # Trackbar to toggle Gaussian blur (0=off, 1=on).
    # Blur reduces noise but can weaken edges.
    cv.createTrackbar("Use Gaussian Blur", window_name, 0, 1, lambda x: None)  # 0=disabled, 1=enabled.

# Initialize trackbar window and create sliders.
trackbar_window = "Trackbars"
create_trackbars(trackbar_window)

### Step 3: Main Interactive Loop
# Infinite loop: Continuously updates based on trackbar changes.
while True:
    # Get current trackbar values.
    low_threshold = cv.getTrackbarPos("Canny Low", trackbar_window)
    high_threshold = cv.getTrackbarPos("Canny High", trackbar_window)
    use_gaussian = cv.getTrackbarPos("Use Gaussian Blur", trackbar_window) > 0  # Boolean: True if >0.

    # Optional Gaussian Blur: Smooths the image to reduce noise.
    # window (5, 5): 5x5 Gaussian window.
    # Sigma=0: Auto-computes standard deviation from window size.
    # Real images have noise causing false edges. So, blur helps Canny focus on true object boundaries.
    input_for_canny = resized_gray.copy()
    if use_gaussian:
        input_for_canny = cv.GaussianBlur(resized_gray, (5, 5), 0)

    # Apply Canny Edge Detection: Multi-stage algorithm for identify the edges in images.
    # The Lower value of  thresholdidentify the Weak edges (suppressed if not connected to strong).
    # The High threshold value for Strong edges.
    # Canny is Optimal for object edges detection because it reduces false positives/negatives compared to simple gradients.
    # the Output is Binary image (255=edges, 0=background). Essential input for findContours (binary format required).
    # For this image: Tune to highlight 4 objects' outlines without internal noise.
    edged = cv.Canny(input_for_canny, low_threshold, high_threshold)

    # Display the edge map for tuning feedback.
    cv.imshow('Canny Edges', edged)

    # Step 4: Find Contours from the Edge Image.
    contours, hierarchy = cv.findContours(edged.copy(),  # copy because findContours modifies input in-place, thus, it preserves edged for display.
                                           cv.RETR_EXTERNAL,        # Retrieve only the outer boundary of the object
                                           cv.CHAIN_APPROX_SIMPLE)  # Compresses contours, horizontal/vertical lines, to 2 points which saves memory 

    # Step 5: Draw Contours on Original Color Image for Visualization.
  
    # Copy original to preserves colors for intuitive viewing
    # Parameters:
    # - contours: All found contours.
    # - -1: Draw all (index -1 = full list).
    # - (0, 255, 0): BGR green (blue=0, green=255, red=0)—bright, visible on most backgrounds.
    # - 3: Line thickness (pixels)—thick enough to see without overwhelming.
    image_contours = resized_img.copy()
    cv.drawContours(image_contours, contours, -1, (0, 255, 0), 3)

    # Display the image with contours.
    cv.imshow('Contours', image_contours)

    # Print contour count.
    # To verifies objective (tune until ==4).
    current_count = len(contours)
    if 'prev_count' not in locals():
        prev_count = current_count
    if current_count != prev_count:
        print("Number of Contours found =", current_count)
        prev_count = current_count

    # Exit condition: Press 'q' to quit.
    # & 0xFF: Masks to last 8 bits (cross-platform key code handling).
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup: Close all windows.
cv.destroyAllWindows()

"""
Running Results and Optimal Settings:
- Without Gaussian Blur: Best at Canny Low=100, High=550 
  Number of Contours found = 4
  (Clean edges; low connects object boundaries, high filters noise.)
- With Gaussian Blur: Best at Canny Low=314, High=100
  Number of Contours found = 4
  (Blur smooths noise but weakens gradients, so higher low threshold compensates.)

Answers to Exercise Questions:

1) Best Filters and Circumstances:
   - Canny Edge Detection: Not a 'filter' but an algorithm for detecting edges via gradients and thresholding.
     Canny is best for: Complex, noisy images needing precise boundaries (e.g., object segmentation, tracking).
     It is used for: Multi stage (gradient, suppression and hysteresis) reduces false edges, robust to moderate noise.
     Use with Gaussian pre-filter for very noisy/low contrast scenes (e.g., poor lighting) to suppress artifacts.
     Canny detection is usefull in many application like Object detection, robotics (e.g., part picking), medical imaging.
   - Binarization (e.g., cv2.threshold): Converts grayscale to binary (black/white) based on intensity threshold.
     Binarization is best for: Simple, uniform images with clear object background separation (e.g., scanned documents, high-contrast photos).
     It is used because it is fast and creates sharp boundaries for contours, but sensitive to noise/illumination variations (can fragment edges).
     Negative: Loses gradient info, use adaptive thresholding (e.g., cv2.adaptiveThreshold) for uneven lighting.

2) Improving Pre-processing Accuracy via Image Acquisition:
   - Optimal Lighting: Capture under better lightning.
   - Uniform Background: Use a plain, contrasting backdrop.
   - High-Quality Capture: Use high-resolution camera (e.g., 12MP+)
"""
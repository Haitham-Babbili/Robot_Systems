import cv2 as cv
import numpy as np


### Step 1: Load the Image and Convert to Grayscale
image_path = r"C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\star.png"
img = cv.imread(image_path)
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)."

# Convert to grayscale (1-channel: height x width).
gray_image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

### Step 2: Binarization Method - Threshold for Segmentation
#----------------------------------------------#
# Apply global thresholding to create a binary mask (white object on black background).
# That will seperate the image from background for analysis and find contours. It is simple and fast for uniform.
ret, binary_thresh = cv.threshold(gray_image, 127, 255, cv.THRESH_BINARY)
contours_binary, hierarchy_binary = cv.findContours(binary_thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE) # the binary image.
main_contour_binary = min(contours_binary, key=cv.contourArea)                                           # Select the smallest contour by area.
#---------------------------------------------#

### Step 3: Canny Edge Detection Method - For Outline Detection
#----------------------------------------------#
# Apply Canny to detect edges (sudden intensity changes).
# Canny will finds boundaries robustly via gradients. It is good for noisy/variable images.
edges = cv.Canny(gray_image, 50, 150) # Low threshold=50, High threshold=150
canny_contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE) # Find contours from the edge map to extracts outline from detected edges.
main_contour_canny = min(canny_contours, key=cv.contourArea)                         # Select the smallest contour by area.
#---------------------------------------------#

### Step 4: Calculate Centroid Using Moments
# Create copies of the original to view in separate windows.
canny_result = img.copy()  # For Canny overlay.
binary_result = img.copy() # For binarization overlay.

# Function to compute centroid (x, y) from a contour using moments.
# Where Centroid is center of mass for the shape (m10/m00, m01/m00).
def calculate_centroid(contour):
    M = cv.moments(contour)             # Compute all moments as a dictionary.
    if M["m00"] != 0:                   # Check non-zero area (m00 = total "mass") to prevents ZeroDivisionError if contour is empty. 
        cX = int(M["m10"] / M["m00"])   # x-coordinate (rounded to pixel).
        cY = int(M["m01"] / M["m00"])   # y-coordinate.
        return cX, cY
    else:
        print("Warning: Zero area contour, segmentation may have failed.")
        return 0, 0

# Compute centroids for each method.
binary_cx, binary_cy = calculate_centroid(main_contour_binary)  # Binarization.
canny_cx, canny_cy = calculate_centroid(main_contour_canny)     # Canny.

### Step 5: Visualize and Output Results
# Draw on Canny result: Green filled circle at centroid + label.
cv.circle(canny_result, (canny_cx, canny_cy), 5, (0, 255, 0), -1)           # Center, radius=5 (small dot), green BGR, filled (-1).
cv.putText(canny_result, "Canny Center", (canny_cx - 20, canny_cy - 10), 
            cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)                   # Label above-left; scale=0.5 (small), thickness=2 (bold).
print(f"Coordinates using Canny Filter: ({canny_cx}, {canny_cy})")

# Draw on Binarization result: Cyan filled circle + label.
cv.circle(binary_result, (binary_cx, binary_cy), 5, (255, 255, 0), -1)      # Cyan BGR for contrast.
cv.putText(binary_result, "Binary Center", (binary_cx - 20, binary_cy - 10), 
            cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
print(f"Coordinates using Binarization Filter: ({binary_cx}, {binary_cy})")

### Step 6: Display Results
# Show separate windows for comparison.
cv.imshow("Canny Filter Result", canny_result)
cv.imshow("Binarization Filter Result", binary_result)

# Wait for keypress (0 = infinite) and close windows.
cv.waitKey(0)
cv.destroyAllWindows()

"""
Running Results (for star.png):
- Coordinates using Canny Filter: (88, 113)
- Coordinates using Binarization Filter: (88, 113)
star.png is clean image. Hence, both methods isolate the full shape accurately.

Step by Step Process to Find the image's center:
1. Convert image to grayscale (focus on intensity, ignore color noise).
2. Pre-process: Binarization (threshold to binary mask).
                Canny (edge detection for outlines).
3. Find contours from the processed image and select the smallest.
4. Calculate moments of the contour.
5. Compute centroid coordinates: x = m10 / m00, y = m01 / m00 (if area m00 > 0).
6. Visualize: Draw circle at center on original image and display.

The If statment add robustness to the code.
The if M["m00"] != 0 check avoids division-by-zero errors. 
This happens if segmentation fails (e.g., threshold too high/low, zero-area contour).
It ensures the code runs even with imperfect pre-processing, fallback to (0,0) or add custom handling.
"""
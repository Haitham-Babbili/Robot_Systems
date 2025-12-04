import cv2 as cv
import numpy as np


### Step 1: Load Image
image_path = r"C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\tree.png" 
img = cv.imread(image_path)
assert img is not None, "Error: Image not loaded."

# Convert to Grayscale
gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
img_area = gray_img.shape[0] * gray_img.shape[1]


# Blur for Canny.
gray_blur = cv.GaussianBlur(gray_img, (7, 7), 0)  # window=7x7; sigma=0 (auto).

### Step 2: Function for Orientation
def calculate_orientation(contours, method_name="", use_blur=False):
    #gray_input = gray_blur if use_blur else gray_img
    if not contours:
        print(f"{method_name}: No contours.")
        return 0.0
    
    # Filter: Relaxed (0.1-50% area) for small tree contours (~1953=2.5%).
    # Canny had small areas. Thus, min=0.1% (~80 px) catches them.
    valid_contours = [c for c in contours if 0.001 * img_area < cv.contourArea(c) < 0.5 * img_area]
    
    if not valid_contours:
        return 0.0
    
    # Main: Largest valid (tree).
    main_contour = max(valid_contours, key=cv.contourArea)
    
    # Min area rect.
    rect = cv.minAreaRect(main_contour)
    raw_angle = rect[2]  # -90 to 0.
    if raw_angle < -45:
        raw_angle += 90
    fallback_angle = raw_angle % 180  # 0-180.
    tilt_angle = round(90 - fallback_angle, 1)  # 90 - for upright tilt .
    
    # Use tilt as primary vs vector as alt if needed.
    return tilt_angle  # Change to vector_angle if preferred.

### Step 3: Canny Method (with Blur)
# Canny: Low thresh + blur for weak edges.
edges = cv.Canny(gray_blur, 10, 50)  # Very low: 10 (connect weak), 50 (noise filter; tuned for low-contrast).
canny_contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
canny_angle = calculate_orientation(canny_contours, "Canny", use_blur=True)
print(f"Final Canny Angle: {canny_angle}°")

### Step 4: Binarization Method
_, binary = cv.threshold(gray_img, 127, 255, cv.THRESH_BINARY_INV)
binary_contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
binary_angle = calculate_orientation(binary_contours, "Binarization")
print(f"Final Binarization Angle: {binary_angle}°")

### Step 5: Visualize Results
result_img = img.copy()

# Draw valid contours (green) to verify detection.
def draw_valid_contours(img, contours, color=(0, 255, 0), thick=1):
    valid = [c for c in contours if 0.001 * img_area < cv.contourArea(c) < 0.5 * img_area]
    cv.drawContours(img, valid, -1, color, thick)

draw_valid_contours(result_img, canny_contours)  # Canny (green).
draw_valid_contours(result_img, binary_contours)  # Binary (overlaps).

# Box for Binarization.
if binary_contours:
    valid_bin = [c for c in binary_contours if 0.001 * img_area < cv.contourArea(c) < 0.5 * img_area]
    if valid_bin:
        rect_bin = cv.minAreaRect(max(valid_bin, key=cv.contourArea))
        box_bin = cv.boxPoints(rect_bin)
        box_bin = np.intp(box_bin)
        cv.drawContours(result_img, [box_bin], 0, (255, 0, 0), 2)  # Blue box.
        p1_bin = tuple(box_bin[2])
        p2_bin = tuple(box_bin[3])
        cv.line(result_img, p1_bin, p2_bin, (0, 0, 0), 3)  # Black box side.

# Text (top-left).
cv.putText(result_img, f"Canny: {canny_angle} deg", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
cv.putText(result_img, f"Binary: {binary_angle} deg", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv.imshow("Orientation Results", result_img)
cv.waitKey(0)
cv.destroyAllWindows()

"""
Angle using:
- Canny: ~ 20.9°  
- Binarization: ~ 21.1°
"""
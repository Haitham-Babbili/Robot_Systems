import cv2 as cv
import numpy as np


# Load the image
image_path = r"C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\piece03.png" 
img = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)"


# Resize the image
img_resize = cv.resize(img, (260, 180))

# Create a window to display the images
cv.namedWindow('Binarized Images')

# Function to update the threshold values
def apply_threshold(val):
    # Get the current threshold values from the trackbars, which will start from zero
    thresholdValue = cv.getTrackbarPos('Threshold', 'Binarized Images')
    
    # Apply different binarization methods with the current threshold value
    ret, thresh1  = cv.threshold(img_resize, thresholdValue, 255, cv.THRESH_BINARY)     #Good for clean binary segmentation.
    ret, thresh2  = cv.threshold(img_resize, thresholdValue, 255, cv.THRESH_BINARY_INV) #Useful for dark objects on light backgrounds.
    ret, thresh3  = cv.threshold(img_resize, thresholdValue, 255, cv.THRESH_TRUNC)      #Preserves details above threshold but caps them.
    ret, thresh4  = cv.threshold(img_resize, thresholdValue, 255, cv.THRESH_TOZERO)     #Darkens below threshold without full binarization.
    ret, thresh5  = cv.threshold(img_resize, thresholdValue, 255, cv.THRESH_TOZERO_INV) #Darkens above threshold.

    # Stack images horizontally
    images = np.hstack((img_resize, thresh1, thresh2, thresh3, thresh4, thresh5))

    # Display the stacked images
    cv.imshow('Binarized Images', images)

# Create a trackbar for threshold value starting from 0 (Black) to 255 (White)
cv.createTrackbar('Threshold', 'Binarized Images', 0, 255, apply_threshold)

# Initialize the display with the default threshold value
apply_threshold(0)

# Wait for a key press and close the windows
cv.waitKey(0)
cv.destroyAllWindows()


# Q
'''
Answers:
Since the Grayscale images that have 8-bit (unit8), it means that it have pixel values 0-255. 
The optimal threshold often intensity of pixel values range lies between 0 (Black) and 255 (White).

For "piece03" image with 8-bit, the pixl value 91-128 likely captures the object's best and effectively across methods with minimal noise in all images.
The trackbar's range matches the Grayscale images pixel values(0-255), allowing precise control over where the "cutoff" happens.
Limiting to 0-255 ensures the slider is intuitive and covers all valid intensities without redundancy.Exceeding 255 would not be useful to output image.
Less than zero every thing is Black.
'''

import cv2
import os

# Function to show the image
def img_show(img):
    cv2.imshow("win", img)
    cv2.waitKey(0)          # wait until any key is pressed to close the image
    cv2.destroyAllWindows() # close all image windows after showing


# Load the image
image_path = r'C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\Original.png' 
img = cv2.imread(image_path)
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)"

# Extract image properties
height, width, Channels = img.shape   #colored image has 3 deminsions

# Print image properties
print("Image Properties:")
print(img.shape)                            # Shape will return the (Height, Width, Channels)
print(f"Image Height: {height}")            # Number of rows in the image
print(f"Image Width: {width}")              # Number of Columns in the image
print(f"Image Color Channels: {Channels}")  # How many color channel in the image
print(f"CV Image Data Type: ",img.dtype)   # Data type of the image pixels

# Show the image
img_show(img)


# Q 1
'''                                         
Image Properties:
(540, 1050, 3)
Image Height: 540
Image Width: 1050
Image Color Channels: 3
CV Image Data Type: uint8

'''

# Q 2

'''
The key property is the number of color channels in an image, 
which determines how OpenCV processes and interprets it during read/load.

By defult, Open CV function cv.imread(), without specifying any flags, it will returen 
image array that has a shape of (Height, Width, Channels), where:
-Height and Width represent the pixel dimensions of the image.
-Channels is set to 3 by default.
This 3-channel in OpenCV is the color image in BGR format (Blue, Green, Red channels).

This function will read the image as color image even if it is gray image. 
This happens because OpenCV, by default, assumes a 3-channel image unless explicitly told to load it as grayscale.
i.e, cv.imshow('image.png',cv2.IMREAD_GRAYSCALE)
'''
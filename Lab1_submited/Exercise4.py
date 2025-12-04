import cv2 as cv
import numpy as np

# Load the image
image_path = r"C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\colormap.jpg" 
img = cv.imread(image_path)
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)"



# Function to extract color channels
def exrt_color_cha(image):
    blue_channel = image[:, :, 0]
    green_channel = image[:, :, 1]
    red_channel = image[:, :, 2]
    List_gray = [blue_channel, red_channel , green_channel]
    return List_gray, blue_channel, green_channel, red_channel

# Creating function To show color channel with its actual color. It takes 3 color channels as input 
def color_merge(red_channel,green_channel,blue_channel):
    # Create colorized versions of the channels
    red_colored = cv.merge([np.zeros_like(red_channel), np.zeros_like(red_channel), red_channel])
    green_colored = cv.merge([np.zeros_like(green_channel), green_channel, np.zeros_like(green_channel)])
    blue_colored = cv.merge([blue_channel, np.zeros_like(blue_channel), np.zeros_like(blue_channel)])
    List_color = [red_colored,green_colored,blue_colored]
    return List_color


# Function to display both colored and grayscaled images
def show_channels(List_gray,List_color,originale_image):
    
    # Group Grayscale channels horizontally (2D: (H, 3W))
    gray_Images = np.hstack(List_gray)
    
    # Convert grayscale hstack to 3-channel BGR (duplicate gray across channels for display)
    # This makes it compatible with color hstack: (H, 3W, 3)
    gray_3ch = cv.merge([gray_Images, gray_Images, gray_Images])

    # Group Color channels horizontally (3D: (H, 3W, 3))
    color_Images = np.hstack(List_color)

    # Vertical stack to create 2x3 grid: top=grays, bottom=colors (both 3D now)
    grid = np.vstack((gray_3ch, color_Images))  # Shape: (2H, 3W, 3)

    # Show Gray channels images
    cv.imshow("Grayscale images", gray_Images)

    # Show color channels images
    cv.imshow("Color Images", color_Images)

    # Show the full 2x3 grid
    #cv.imshow("2x3 Grid: Grays (Top) + Colors (Bottom)", grid)

    # Show original colored image
    cv.imshow('Original Images', originale_image)

    cv.waitKey(0)  # Wait for a key press to close the window
    cv.destroyAllWindows()  # Close all image windows after showing

# Extract color channels
List_gray, blue_channel, green_channel, red_channel = exrt_color_cha(img)
List_color= color_merge(red_channel,green_channel,blue_channel)

# View the images
show_channels(List_gray,List_color,img)
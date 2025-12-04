import cv2
import numpy


image_path = r'C:\Users\habaxa\Documents\My\Robot Systems\Machine Vision\Lab1\Images Lab 1\colormap.jpg'  
img = cv2.imread(image_path)
assert img is not None, "Error: Could not load image. Check path with os.path.exists(image_path)"

# Function to show the image
def img_show(img):
    cv2.imshow("view", img)
    cv2.waitKey(0) # wait until any key is pressed to close the image
    cv2.destroyAllWindows() # close all image windows after showing


# Function to get colour at a point
def color_function(img, point):
    # The default color format in Open CV is BGR.
    # It's usefull to save every color in a seperate varible then present it as RGB to avoid confusion. 
    B, G, R = img[point[1], point[0]]  # Note: Open CV uses (y, x) format                            
    return int(R), int(G), int(B)      # return R, G, B as intigers

img_show(img)

# Coordinates of the points (replace with actual coordinates from Paint)
p_1 = (387,56)  
p_2 = (228,160)  
p_3 = (398,340)  
p_4 = (128,370)  

# Print the RGB values for the points
print("The RGB value for each point are:")
print("Point 1 RGB:", color_function(img, p_1))
print("Point 2 RGB:", color_function(img, p_2))
print("Point 3 RGB:", color_function(img, p_3))
print("Point 4 RGB:", color_function(img, p_4))


'''
Using paint program, the cordinate forthe four point are: 
point 1 = (387,56)  
point 2 = (228,160)  
point 3 = (398,340)  
point 4 = (128,370) 

Open CV read the image as BGR, so I read the values then save them in variables after that conver them to intigers.

The RGB value for each point after converting to intiger are:
Point 1 RGB: (1, 2, 253)
Point 2 RGB: (101, 253, 215)
Point 3 RGB: (255, 1, 105)
Point 4 RGB: (153, 152, 104)
 
'''
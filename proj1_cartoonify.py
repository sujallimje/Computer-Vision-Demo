# cartoonifier_strong_edges.py
import cv2
import numpy as np

# Load image
img = cv2.imread('person.png')
if img is None:
    raise ValueError("Image not found! Check img path.")

# Step 1: Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 2: Smooth the grayscale image (reduce noise)
gray_blur = cv2.medianBlur(gray, 7)

# Step 3: Detect edges using adaptive threshold
edges = cv2.adaptiveThreshold(gray_blur, 255,
                              cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY,
                              blockSize=9,  # smaller = more local detail
                              C=2)          # lower C = more edges

# --- 🔹 Optional: Darken and thicken edges for a stronger effect ---
edges = cv2.bitwise_not(edges)  # invert edges for better enhancement
edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
edges = cv2.bitwise_not(edges)  # invert back to white background

# Step 4: Smooth the color image using bilateral filter
color = cv2.bilateralFilter(img, d=9, sigmaColor=250, sigmaSpace=250)
color = cv2.bilateralFilter(color, d=9, sigmaColor=250, sigmaSpace=250)  # double pass for smooth cartoon effect

# Step 5: Combine color and edges
cartoon = cv2.bitwise_and(color, color, mask=edges)

# Step 6: Display results
cv2.imshow("Original", img)
cv2.imshow("Edges", edges)
cv2.imshow("Cartoon", cartoon)
cv2.waitKey(0)
cv2.destroyAllWindows()

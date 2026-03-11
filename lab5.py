# ARTI404 – Image Processing (Lab 5)
# Smoothing and Sharpening Filters

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "images")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Load images
# -----------------------------
parrot_bgr = cv2.imread(os.path.join(IMG_DIR, "Parrot.png"))
city_bgr = cv2.imread(os.path.join(IMG_DIR, "Image_A.jpg"))
cat_bgr = cv2.imread(os.path.join(IMG_DIR, "Image_B.jpg"))

if parrot_bgr is None or city_bgr is None or cat_bgr is None:
    raise FileNotFoundError("One or more images could not be loaded from images/.")

parrot = cv2.cvtColor(parrot_bgr, cv2.COLOR_BGR2RGB)
city = cv2.cvtColor(city_bgr, cv2.COLOR_BGR2RGB)
cat = cv2.cvtColor(cat_bgr, cv2.COLOR_BGR2RGB)

# -----------------------------
# Task 1: Unsharp Masking on Parrot
# -----------------------------
blurred_parrot = cv2.GaussianBlur(parrot, (9, 9), 0)
mask = cv2.subtract(parrot, blurred_parrot)
unsharp = cv2.add(parrot, mask)

plt.imsave(os.path.join(OUT_DIR, "task1_parrot_original.png"), parrot)
plt.imsave(os.path.join(OUT_DIR, "task1_parrot_blurred.png"), blurred_parrot)
plt.imsave(os.path.join(OUT_DIR, "task1_parrot_unsharp.png"), unsharp)

# -----------------------------
# Task 2: Smoothing filters on Image_A
# -----------------------------
box7 = cv2.blur(city, (7, 7))
gauss5 = cv2.GaussianBlur(city, (5, 5), 0)
gauss21 = cv2.GaussianBlur(city, (21, 21), 0)

plt.imsave(os.path.join(OUT_DIR, "task2_city_original.png"), city)
plt.imsave(os.path.join(OUT_DIR, "task2_city_box7x7.png"), box7)
plt.imsave(os.path.join(OUT_DIR, "task2_city_gaussian5x5.png"), gauss5)
plt.imsave(os.path.join(OUT_DIR, "task2_city_gaussian21x21.png"), gauss21)

# -----------------------------
# Task 3: Laplacian sharpening on Image_B
# -----------------------------
gray_cat = cv2.cvtColor(cat, cv2.COLOR_RGB2GRAY)
laplacian = cv2.Laplacian(gray_cat, cv2.CV_64F, ksize=3)
laplacian_abs = np.uint8(np.absolute(laplacian))
sharpened_cat = cv2.add(gray_cat, laplacian_abs)

plt.imsave(os.path.join(OUT_DIR, "task3_cat_original_gray.png"), gray_cat, cmap="gray")
plt.imsave(os.path.join(OUT_DIR, "task3_cat_laplacian.png"), laplacian_abs, cmap="gray")
plt.imsave(os.path.join(OUT_DIR, "task3_cat_sharpened.png"), sharpened_cat, cmap="gray")

print("Lab 5 outputs saved to:", OUT_DIR)

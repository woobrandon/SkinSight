import pandas as pd
import numpy as np
import os
import sqlite3
import logging
import cv2
from tqdm import tqdm

print("Running Edge Detection script!")
# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Parameters ===
DB_PATH = "./data/processed/skinsight.db"
PROCESSED_IMAGE_BASE = "./data/processed/HAM10000_images"
RAW_IMAGE_BASE = "./data/raw/HAM10000_images"

# === Running Image Processing ===
for img_filename in tqdm(os.listdir(RAW_IMAGE_BASE), desc=f"Processing"):
    img_path = os.path.join(RAW_IMAGE_BASE, img_filename)
    img = cv2.imread(img_path)

    # === DullRazor Algorithm ===
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=1)
    mask = cv2.erode(mask, None, iterations=1)

    result = cv2.inpaint(img, mask, 3, cv2.INPAINT_NS)
    cv2.imwrite(os.path.join(PROCESSED_IMAGE_BASE, img_filename), result)
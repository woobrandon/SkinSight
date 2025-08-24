import pandas as pd
import numpy as np
import os
import sqlite3
import logging
import cv2

print("Running Edge Detection script!")
# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Parameters ===
DB_PATH = "./data/processed/skinsight.db"

# === Connect to DB and Load Images ===
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute(f"""
SELECT img_path
FROM images
""")


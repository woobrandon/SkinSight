from PIL import Image
import numpy as np
import pandas as pd
import sqlite3
import os
from tqdm import tqdm

conn = sqlite3.connect("./data/processed/skinsight.db")
cursor = conn.cursor()

metadata_df = pd.read_csv("./data/raw/HAM10000_metadata.csv")
metadata_df = metadata_df.set_index("image_id")
metadata_df['sex'] = metadata_df['sex'].apply(lambda x: 1 if x == 'male' else 0)
cursor.execute(f"""DROP TABLE IF EXISTS images""")
# === Creating Database ===
cursor.execute(f"""
CREATE TABLE IF NOT EXISTS images (
    img_id VARCHAR(15) PRIMARY KEY,
    lesion_id VARCHAR(15),
    age INT,
    sex BOOLEAN,
    localization VARCHAR(10),
    dx VARCHAR(10),
    dx_type VARCHAR(10),
    img_path VARCHAR(255) NOT NULL
)
""")
conn.commit()

# Loop over images in folder
image_folder = "./data/raw/HAM10000_images"
data = []

for file in tqdm(os.listdir(image_folder), total = len(os.listdir(image_folder))):
    if file.endswith((".jpg", ".png")):
        img_path = os.path.join(image_folder, file)
        img_id = file.split('.')[0]
        lesgion_id, age, sex, dx, dx_type, localization = metadata_df.loc[img_id, ["lesion_id", "age", "sex", "dx", "dx_type", "localization"]]
        data.append((img_id, lesgion_id, age, sex, dx, dx_type, localization, img_path))

cursor.executemany("""
    INSERT INTO images (img_id, lesion_id, age, sex, dx, dx_type, localization, img_path)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
""", data)
conn.commit()
        
print("Finished inserting to image table")

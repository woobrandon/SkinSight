from PIL import Image
import numpy as np
import pandas as pd
import sqlite3
import os
from tqdm import tqdm

malignant_classes = ['mel', 'akiec', 'bcc']

conn = sqlite3.connect("./data/processed/skinsight.db")
cursor = conn.cursor()

metadata_df = pd.read_csv("./data/raw/HAM10000_metadata.csv")
metadata_df = metadata_df.set_index("image_id")

mean_age = metadata_df['age'].mean()
metadata_df['age'] = metadata_df['age'].fillna(mean_age)

cursor.execute(f"""DROP TABLE IF EXISTS images""")
# === Creating Database ===
cursor.execute(f"""
CREATE TABLE IF NOT EXISTS images (
    img_id VARCHAR(15) PRIMARY KEY,
    lesion_id VARCHAR(15),
    age INT,
    sex VARCHAR(10),
    localization VARCHAR(10),
    dx INT,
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
        lesion_id, age, sex, dx, dx_type, localization = metadata_df.loc[img_id, ["lesion_id", "age", "sex", "dx", "dx_type", "localization"]]
        data.append((img_id, lesion_id, age, sex, dx, dx_type, localization, img_path))

cursor.executemany("""
    INSERT INTO images (img_id, lesion_id, age, sex, dx, dx_type, localization, img_path)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
""", data)
conn.commit()
        
print("Finished inserting to image table")

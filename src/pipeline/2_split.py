import os
import pandas as pd
import sqlite3
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Running split script!")

# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Configuration ===
conn = sqlite3.connect("./data/processed/skinsight.db")
cursor = conn.cursor()

# === Create Train and Test Tables ===
logging.info("Creating train and test tables")
cursor.execute(f"""DROP TABLE IF EXISTS train_images""")
cursor.execute(f"""
CREATE TABLE IF NOT EXISTS train_images (
    img_id VARCHAR(15) PRIMARY KEY,
    lesion_id VARCHAR(15),
    age FLOAT,
    sex VARCHAR(10),
    localization VARCHAR(10),
    dx VARCHAR(10),
    dx_type VARCHAR(10),
    img_filename VARCHAR(255) NOT NULL
)
""")

cursor.execute(f"""DROP TABLE IF EXISTS test_images""")
cursor.execute(f"""
CREATE TABLE IF NOT EXISTS test_images (
    img_id VARCHAR(15) PRIMARY KEY,
    lesion_id VARCHAR(15),
    age FLOAT,
    sex VARCHAR(10),
    localization VARCHAR(10),
    dx VARCHAR(10),
    dx_type VARCHAR(10),
    img_filename VARCHAR(255) NOT NULL
)
""")

# === Load Unique Lesion ID ===
df = pd.read_sql_query("SELECT * FROM images", conn)
lesion_ids = df["lesion_id"].unique()

train_lesions, test_lesions = train_test_split(
    lesion_ids, test_size=0.2, random_state=42
)

train_df = df[df["lesion_id"].isin(train_lesions)]
test_df = df[df["lesion_id"].isin(test_lesions)]

# === Apply StandardScaler on numerical features ===
scaler = StandardScaler()

# Fit only on train, then transform both
train_df["age"] = scaler.fit_transform(train_df[["age"]])
test_df["age"] = scaler.transform(test_df[["age"]])

train_df.to_sql("train_images", conn, if_exists = "replace", index = False)
test_df.to_sql("test_images", conn, if_exists = "replace", index = False)

print("Finished inserting into train and test tables")
print(f"Train set: {len(train_df)} images, Test set: {len(test_df)} images")
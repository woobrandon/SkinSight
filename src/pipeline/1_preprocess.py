import pandas as pd
import sqlite3
import os
import logging
import joblib
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Parameter ===
encoder_output_base = "./src/encoder"

# === Configuration ===
conn = sqlite3.connect("./data/processed/skinsight.db")
cursor = conn.cursor()
chunk_size = 1000

# === Build and save global LabelEncoder ===
logging.info("Building global encoders")
cursor.execute("SELECT DISTINCT dx FROM images")
dx_classes = [row[0] for row in cursor.fetchall()]

cursor.execute("SELECT DISTINCT dx_type FROM images")
dx_type_classes = [row[0] for row in cursor.fetchall()]
encoding_column = 'localization'

dx_encoder = LabelEncoder()
dx_encoder.fit(dx_classes)

global_encoder_path = os.path.join(encoder_output_base, "global_dx_label_encoder.pkl")
os.makedirs(encoder_output_base, exist_ok=True)
joblib.dump(dx_encoder, global_encoder_path)
print(f"Saved dx label encoder at {encoder_output_base}.")

dx_type_encoder = LabelEncoder()
dx_type_encoder.fit(dx_type_classes)

global_encoder_path = os.path.join(encoder_output_base, "global_dx_type_label_encoder.pkl")
os.makedirs(encoder_output_base, exist_ok=True)
joblib.dump(dx_type_encoder, global_encoder_path)
print(f"Saved dx type label encoder at {encoder_output_base}.")
print(dx_classes)
print(dx_type_classes)

# === Build One-Hot Encoding ===
logging.info('Bulding global one-hot encoder...')
localization_classes = []
cursor.execute("SELECT DISTINCT localization FROM images")
localization_classes = [row[0] for row in cursor.fetchall()]

ohe = OneHotEncoder(categories = [localization_classes], sparse_output = False)
ohe.fit([[loc] for loc in localization_classes])

ohe_path = os.path.join(encoder_output_base, f'global_{encoding_column}_onehot_encoder.pkl')
joblib.dump(ohe, ohe_path)
print(f"Saved one-hot encoder for localization at {ohe_path}")


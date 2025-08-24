import pandas as pd
import numpy as np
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

cursor.execute("SELECT DISTINCT localization FROM images")
localization_classes = [row[0] for row in cursor.fetchall()]

loc_ohe = OneHotEncoder(categories=[localization_classes], sparse_output=False, dtype=np.float32)
loc_ohe.fit(pd.DataFrame(localization_classes, columns=["localization"]))

loc_ohe_path = os.path.join(encoder_output_base, "global_localization_onehot_encoder.pkl")
joblib.dump(loc_ohe, loc_ohe_path)
print(f"Saved one-hot encoder for localization at {loc_ohe_path}")

cursor.execute("SELECT DISTINCT sex FROM images")
sex_classes = [row[0] for row in cursor.fetchall()]

sex_ohe = OneHotEncoder(categories=[sex_classes], sparse_output=False, dtype=np.float32)
sex_ohe.fit(pd.DataFrame(sex_classes, columns=["sex"]))

sex_ohe_path = os.path.join(encoder_output_base, "global_sex_onehot_encoder.pkl")
joblib.dump(sex_ohe, sex_ohe_path)
print(f"Saved one-hot encoder for sex at {sex_ohe_path}")


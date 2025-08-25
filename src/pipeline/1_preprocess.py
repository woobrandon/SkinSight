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

encoding_cols = ['localization', 'sex', 'dx_type']

dx_encoder = LabelEncoder()
dx_encoder.fit(dx_classes)

global_encoder_path = os.path.join(encoder_output_base, "global_dx_label_encoder.pkl")
os.makedirs(encoder_output_base, exist_ok=True)
joblib.dump(dx_encoder, global_encoder_path)
print(f"Saved dx label encoder at {encoder_output_base}.")

# === Build One-Hot Encoding ===
logging.info('Bulding global one-hot encoder...')

for col in encoding_cols:
    cursor.execute(f"SELECT DISTINCT {col} FROM images")
    classes = [row[0] for row in cursor.fetchall()]

    ohe = OneHotEncoder(categories=[classes], sparse_output=False, dtype=np.float32)
    ohe.fit(pd.DataFrame(classes, columns=[col]))
    ohe_path = os.path.join(encoder_output_base, f"global_{col}_onehot_encoder.pkl")
    joblib.dump(ohe, ohe_path)

    print(f"Saved one-hot encoder for {col} at {ohe_path}")

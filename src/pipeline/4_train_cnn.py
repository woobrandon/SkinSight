import pandas as pd
import numpy as np
import os
import logging
import sqlite3
import time
import joblib
import shutil
import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

print("Running CNN training script!")
# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Parameters ===
DB_PATH = "./data/processed/skinsight.db"
ENCODER_DIR = "./src/encoder"
MODEL_OUTPUT_PATH = "./model"
PROCESSED_IMAGE_BASE = "./data/processed/HAM10000_images"
EXPERIMENT_PATH = "./experiments"
EXPERIMENT_NAME = "SkinSightCNN-CPU"
IMG_SIZE = (300, 300)
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 5e-5
EARLY_STOPPING = True
PATIENCE = 5
FIXED_THRESHOLD = 0.5
DATETIME = time.strftime('%Y%m%d-%H%M%S')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RESUME_TRAINING = False # set to False if want a fresh run
BINARY_CLASSIFICATION = True
malignant_boost = 2.0 # Penalty to false negative

malignant_classes = ['mel', 'akiec', 'bcc']
benign_classes = ['nv', 'bkl', 'df', 'vasc']
feature_cols = []
feature_cols = ["age", "sex", "localization"]

# === MLflow Stepup ===
logging.info("Setting up MLflow...")
mlflow.set_tracking_uri("./mlruns")

if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    mlflow.create_experiment(EXPERIMENT_NAME)

mlflow.set_experiment(EXPERIMENT_NAME)

# === Connect to DB and Load Label and One-Hot Encoders ===
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

dx_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_dx_label_encoder.pkl"))
dx_type_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_dx_type_onehot_encoder.pkl"))
loc_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_localization_onehot_encoder.pkl"))
sex_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_sex_onehot_encoder.pkl"))

num_classes_dx = 2 if BINARY_CLASSIFICATION else len(dx_encoder.classes_)

# === Dataset ===
class SkinDataset(Dataset):
    def __init__(self, df, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols):
        self.df = df
        self.dx_encoder = dx_encoder
        self.dx_type_encoder = dx_type_encoder
        self.loc_encoder = loc_encoder
        self.sex_encoder = sex_encoder
        self.feature_cols = feature_cols if feature_cols else []

        self.encoded_loc_cols = []
        if "localization" in df.columns:
            loc_encoded = self.loc_encoder.transform(self.df[["localization"]])
            loc_df = pd.DataFrame(loc_encoded, index=self.df.index,
                                columns=[f"loc_{i}" for i in range(loc_encoded.shape[1])])
            self.df = pd.concat([self.df.drop(columns=["localization"]), loc_df], axis=1)
            self.encoded_loc_cols = loc_df.columns.tolist()
            
        self.encoded_sex_cols = []
        if "sex" in df.columns:
            sex_encoded = self.sex_encoder.transform(self.df[["sex"]])
            sex_df = pd.DataFrame(sex_encoded, index=self.df.index,
                                columns=[f"sex_{i}" for i in range(sex_encoded.shape[1])])
            self.df = pd.concat([self.df.drop(columns=["sex"]), sex_df], axis=1)
            self.encoded_sex_cols = sex_df.columns.tolist()

        self.encoded_dx_type_cols = []
        if "dx_type" in df.columns:
            dx_type_encoded = self.dx_type_encoder.transform(self.df[["dx_type"]])
            dx_type_df = pd.DataFrame(dx_type_encoded, index=self.df.index,
                                columns=[f"dx_type_{i}" for i in range(dx_type_encoded.shape[1])])
            self.df = pd.concat([self.df.drop(columns=["dx_type"]), dx_type_df], axis=1)
            self.encoded_dx_type_cols = dx_type_df.columns.tolist()

        self.final_feature_cols = [c for c in self.feature_cols if c not in ["localization", "sex", "dx_type"]] + self.encoded_loc_cols + self.encoded_sex_cols + self.encoded_dx_type_cols
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        transform = transforms.Compose([
                transforms.Resize(IMG_SIZE),
                transforms.ToTensor(),
            ])
        img = transform(Image.open(os.path.join(PROCESSED_IMAGE_BASE, row['img_filename'])).convert("RGB"))

        if BINARY_CLASSIFICATION:
            dx_label = torch.tensor(int(row['dx']), dtype=torch.long)
        else:
            dx_label = torch.tensor(self.dx_encoder.transform([row['dx']])[0], dtype=torch.long)

        features = torch.tensor([], dtype=torch.float32) if not self.final_feature_cols else torch.tensor(row[self.final_feature_cols].values.astype(np.float32))

        return img, features, dx_label

# === CNN ===
class CNN(nn.Module):
    def __init__(self, num_classes_dx, num_features = None, img_size = (224, 224)):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding = 1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding = 1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding = 1)
        self.pool = nn.MaxPool2d(2, 2)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, *img_size)
            out = self.pool(F.relu(self.conv1(dummy)))
            out = self.pool(F.relu(self.conv2(out)))
            out = self.pool(F.relu(self.conv3(out)))
            flatten_dim = out.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flatten_dim, 256)
        self.dropout = nn.Dropout(0.3)

        self.num_features = num_features
        if num_features > 0:
            self.feature_fc = nn.Linear(num_features, 64)
            combined_dim = 256 + 64
        else:
            combined_dim = 256

        self.fc_dx = nn.Linear(combined_dim, num_classes_dx)

    def forward(self, x, features):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))

        # Combine with metadata
        if self.num_features > 0 and features is not None and features.numel() > 0:
            f = F.relu(self.feature_fc(features))
            x = torch.cat((x, f), dim=1)

        dx_out = self.fc_dx(x)
        return dx_out

# === Helper Function: Get Latest Run ===
def find_latest_run(experiment_path):
    run_dirs = [d for d in os.listdir(experiment_path) if d.startswith("run_")]
    if not run_dirs:
        return None
    run_dirs.sort()  # chronological
    latest_run_dir = os.path.join(experiment_path, run_dirs[-1])
    return latest_run_dir

# === Load Dataframes from DB ===
df = pd.read_sql_query("SELECT * FROM train_images", conn)

if BINARY_CLASSIFICATION:
    df["dx"] = df["dx"].apply(lambda x: 1 if x in malignant_classes else 0)
    dx_classes = [0, 1]
    dx_encoder = LabelEncoder()
    dx_encoder.fit(dx_classes)

groups = df["lesion_id"].values

# === Adjust Class Weights ===
class_counts = df['dx'].value_counts().to_dict()
total_samples = len(df)

if BINARY_CLASSIFICATION:
    weights = {}
    for cls, count in class_counts.items():
        w = total_samples / (2 * count)  # basic weight
        if cls == 1:  # malignant
            w *= malignant_boost
        weights[cls] = w
    class_weights = torch.tensor([weights[0], weights[1]], dtype=torch.float32).to(DEVICE)
else:
    # multi-class
    weights = pd.Series(1.0, index=dx_encoder.classes_)
    for cls in malignant_classes:
        weights[cls] = (total_samples / (len(malignant_classes) * class_counts[cls])) * malignant_boost
    class_weights = torch.tensor(weights.values, dtype=torch.float32).to(DEVICE)

# === Train and Test Split ===
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["dx"]  # maintain class ratio
)

# === Run Parameters ===
start_epoch = 0
best_val_loss, best_fnr = float("inf"), float("inf")
best_val_path, best_fnr_path = None, None
latest_run_dir = find_latest_run(EXPERIMENT_PATH)

if RESUME_TRAINING and latest_run_dir:
    last_checkpoint_path = os.path.join(latest_run_dir, "checkpoints", "last.pt")
    if os.path.exists(last_checkpoint_path):
        checkpoint = torch.load(last_checkpoint_path, map_location=DEVICE)
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_fnr = checkpoint.get("best_fnr", float("inf"))
        logging.info(f"Starting from epoch {start_epoch}")

# === Create New Run Dir if Fresh Start ===
if not latest_run_dir or not RESUME_TRAINING:
    latest_run_dir = os.path.join(EXPERIMENT_PATH, f"run_{DATETIME}")
    os.makedirs(latest_run_dir, exist_ok=True)

# === CNN Training and Evaluation ===
logging.info("Beginning Training CNN")

patience_counter = 0

train_dataset = SkinDataset(train_df, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols)
train_loader = DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True)

val_dataset = SkinDataset(val_df, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols)
val_loader = DataLoader(val_dataset, batch_size = BATCH_SIZE, shuffle = False)

num_features = len(train_dataset.final_feature_cols)
model = CNN(num_classes_dx = num_classes_dx, num_features = num_features, img_size = IMG_SIZE).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
criterion_dx = nn.CrossEntropyLoss(weight=class_weights)

os.makedirs(latest_run_dir, exist_ok=True)
checkpoint_path = os.path.join(latest_run_dir, "last.pt")

malignant_ids = torch.tensor([1], device=DEVICE) if BINARY_CLASSIFICATION else torch.tensor(dx_encoder.transform(malignant_classes), device=DEVICE)

with mlflow.start_run(run_name=f"{DATETIME}_run", nested=False) as run:
    mlflow.log_params({
        "batch_size": BATCH_SIZE,
        "num_epoch": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "malignant_boost": malignant_boost
    })

    for epoch in range(start_epoch, NUM_EPOCHS):
        model.train()
        running_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
        for images, features, dx_labels in loop:
            images, features, dx_labels = images.to(DEVICE), features.to(DEVICE), dx_labels.to(DEVICE)

            dx_out = model(images, features)
            loss = criterion_dx(dx_out, dx_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        logging.info(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Train Loss: {avg_train_loss:.4f}")

        # === Validation ===
        model.eval()
        val_loss, correct_dx, total = 0.0, 0, 0
        fn, tp, fp, tn, total_malignant, total_benign = 0, 0, 0, 0, 0, 0

        with torch.no_grad():
            all_probs = []
            all_labels = []
            for images, features, dx_labels in val_loader:
                images, features, dx_labels = images.to(DEVICE), features.to(DEVICE), dx_labels.to(DEVICE)
                dx_out = model(images, features)
                loss = criterion_dx(dx_out, dx_labels)
                val_loss += loss.item()

                probs = F.softmax(dx_out, dim=1)[:, 1]
                preds = (probs > FIXED_THRESHOLD).long()

                all_probs.append(probs.cpu())
                all_labels.append(dx_labels.cpu())

                # Accuracy tracking
                total += dx_labels.size(0)
                correct_dx += preds.eq(dx_labels).sum().item()

                is_malignant = torch.isin(dx_labels, malignant_ids)
                pred_malignant = preds == 1

                # Count
                tp += ((is_malignant) & (pred_malignant)).sum().item()
                fn += ((is_malignant) & (~pred_malignant)).sum().item()
                fp += ((~is_malignant) & (pred_malignant)).sum().item()
                tn += ((~is_malignant) & (~pred_malignant)).sum().item()

                total_malignant += is_malignant.sum().item()
                total_benign += (~is_malignant).sum().item()

            avg_val_loss = val_loss / len(val_loader)
            dx_acc = 100.0 * correct_dx / total
            fnr = fn / total_malignant if total_malignant > 0 else 0.0
            fpr = fp / total_benign if total_benign > 0 else 0.0

            mlflow.log_metric("train_loss", avg_train_loss, step=epoch+1)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch+1)
            mlflow.log_metric("val_dx_acc", dx_acc, step=epoch+1)
            mlflow.log_metric("val_fnr", fnr, step=epoch+1)
            mlflow.log_metric("val_fpr", fpr, step=epoch+1)

            logging.info(f"Validation Loss: {avg_val_loss:.4f}, DX Acc: {dx_acc:.2f}%, FNR: {fnr:.4f}, FPR: {fpr}: (FN={fn}, TP={tp}, FP={fp}, TN={tn})")

            checkpoint = {
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "best_fnr": best_fnr
            }

            torch.save(checkpoint, checkpoint_path)

            os.makedirs(MODEL_OUTPUT_PATH, exist_ok=True)

            if fnr < best_fnr:
                best_fnr = fnr
                best_fnr_path = os.path.join(MODEL_OUTPUT_PATH, f"best_fnr_{DATETIME}.pt")
                torch.save(checkpoint, best_fnr_path)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_val_path = os.path.join(MODEL_OUTPUT_PATH, f"best_val_loss_{DATETIME}.pt")
                torch.save(checkpoint, best_val_path)
                patience_counter = 0
            elif EARLY_STOPPING:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    logging.info("⏹️ Early stopping triggered! Stopping training.")
                    break

# === Saving Best Model ===
logging.info("\n🔍 Selecting best model...")

os.makedirs(MODEL_OUTPUT_PATH, exist_ok=True)

if best_val_path:
    final_val_loss_path = os.path.join(MODEL_OUTPUT_PATH, f"final_best_val_loss_{DATETIME}.pt")
    shutil.copy(best_val_path, final_val_loss_path)
    logging.info(f"✅ Final best model (val loss) saved to {final_val_loss_path}")

if best_fnr_path:
    final_fnr_path = os.path.join(MODEL_OUTPUT_PATH, f"final_best_fnr_{DATETIME}.pt")
    shutil.copy(best_fnr_path, final_fnr_path)
    logging.info(f"✅ Final best model (FNR) saved to {final_fnr_path}")

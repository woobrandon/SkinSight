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
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

print("Running CNN training script!")
# === Configure Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s:%(message)s")
logger = logging.getLogger(__name__)

# === Parameters ===
DB_PATH = "./data/processed/skinsight.db"
ENCODER_DIR = "./src/encoder"
MODEL_OUTPUT_PATH = "./model"
EXPERIMENT_PATH = "./experiments"
EXPERIMENT_NAME = "SkinSightCNN-CPU"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_FOLDS = 3
EARLY_STOPPING = True
PATIENCE = 5
DATETIME = time.strftime('%Y%m%d-%H%M%S')
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RESUME_TRAINING = False # set to False if want a fresh run
BINARY_CLASSIFICATION = True
malignant_boost = 2.8 # Penalty to false negative

malignant_classes = ['mel', 'akiec', 'bcc']
benign_classes = ['nv', 'bkl', 'df', 'vasc']
feature_cols = []
feature_cols = ["age", "sex", "localization"]

# === MLflow Stepup ===
logging.info("Setting up MLflow...")
mlflow.set_tracking_uri(f"./mlruns")
mlflow.set_experiment(EXPERIMENT_NAME)

# === Connect to DB and Load Label and One-Hot Encoders ===
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

dx_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_dx_label_encoder.pkl"))
dx_type_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_dx_type_label_encoder.pkl"))
loc_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_localization_onehot_encoder.pkl"))
sex_encoder = joblib.load(os.path.join(ENCODER_DIR, "global_sex_onehot_encoder.pkl"))

num_features = 0
if "age" in feature_cols:
    num_features += 1
if "localization" in feature_cols:
    num_features += loc_encoder.categories_[0].shape[0]
if "sex" in feature_cols:
    num_features += sex_encoder.categories_[0].shape[0]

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

        self.final_feature_cols = [c for c in self.feature_cols if c not in ["localization", "sex"]] + self.encoded_loc_cols + self.encoded_sex_cols
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        transform = transforms.Compose([
                transforms.Resize(IMG_SIZE),
                transforms.ToTensor(),
            ])
        img = transform(Image.open(row['img_path']).convert("RGB"))

        if BINARY_CLASSIFICATION:
            dx_label = torch.tensor(int(row['dx']), dtype=torch.long)
        else:
            dx_label = torch.tensor(self.dx_encoder.transform([row['dx']])[0], dtype=torch.long)

        dx_type_label = torch.tensor(self.dx_type_encoder.transform([row['dx_type']])[0], dtype = torch.long)

        features = torch.tensor([], dtype=torch.float32) if not self.final_feature_cols else torch.tensor(row[self.final_feature_cols].values.astype(np.float32))


        return img, features, dx_label, dx_type_label

# === CNN ===
class CNN(nn.Module):
    def __init__(self, num_classes_dx, num_classes_dx_type = len(dx_type_encoder.classes_), num_features = None):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding = 1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding = 1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding = 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(128 * 28 * 28, 256)

        self.num_features = num_features
        if num_features > 0:
            self.feature_fc = nn.Linear(num_features, 64)
            combined_dim = 256 + 64
        else:
            combined_dim = 256

        self.fc_dx = nn.Linear(combined_dim, num_classes_dx)
        self.fc_dx_type = nn.Linear(combined_dim, num_classes_dx_type)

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
        dx_type_out = self.fc_dx_type(x)
        return dx_out, dx_type_out

# === Helper Function: Get Latest Run ===
def find_latest_run(experiment_path):
    run_dirs = [d for d in os.listdir(experiment_path) if d.startswith("run_")]
    if not run_dirs:
        return None
    run_dirs.sort()  # chronological
    latest_run_dir = os.path.join(experiment_path, run_dirs[-1])
    return latest_run_dir

# === Load Dataframes from DB ===
train_df = pd.read_sql_query("SELECT * FROM train_images", conn)

if BINARY_CLASSIFICATION:
    train_df["dx"] = train_df["dx"].apply(lambda x: 1 if x in malignant_classes else 0)
    dx_classes = [0, 1]
    dx_encoder = LabelEncoder()
    dx_encoder.fit(dx_classes)

train_dataset = SkinDataset(train_df, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols)
groups = train_df["lesion_id"].values
gkf = GroupKFold(n_splits = NUM_FOLDS)

# === Adjust Class Weights ===
class_counts = train_df['dx'].value_counts().to_dict()
total_samples = len(train_df)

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

# === Run Parameters ===
start_fold, start_epoch = 0, 0
best_val_loss, best_fnr = float("inf"), float("inf")
latest_run_dir = find_latest_run(EXPERIMENT_PATH)

if RESUME_TRAINING and latest_run_dir:
    last_checkpoint_path = os.path.join(latest_run_dir, "checkpoints", "last.pt")
    if os.path.exists(last_checkpoint_path):
        checkpoint = torch.load(last_checkpoint_path, map_location=DEVICE)
        start_fold = checkpoint.get("fold_index", 0)
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_fnr = checkpoint.get("best_fnr", float("inf"))
        logging.info(f"Resuming fold {start_fold+1}, starting from epoch {start_epoch}")

# === Create New Run Dir if Fresh Start ===
if not latest_run_dir or not RESUME_TRAINING:
    latest_run_dir = os.path.join(EXPERIMENT_PATH, f"run_{DATETIME}")
    os.makedirs(latest_run_dir, exist_ok=True)

# === CNN Training and Evaluation ===
for fold_index, (train_index, val_index) in enumerate(tqdm(gkf.split(train_df, groups=groups), total=gkf.get_n_splits(), desc="Cross-validation Folds")):
    if fold_index < start_fold:  # skip completed folds
        continue
    
    logging.info(f"\n=== Fold {fold_index+1} ===")

    train_fold, val_fold = train_df.iloc[train_index], train_df.iloc[val_index]
    train_dataset, val_dataset = SkinDataset(train_fold, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols), SkinDataset(val_fold, dx_encoder, dx_type_encoder, loc_encoder, sex_encoder, feature_cols)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = CNN(num_classes_dx=num_classes_dx, num_features=num_features).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
    criterion_dx = nn.CrossEntropyLoss(weight=class_weights)
    criterion_dx_type = nn.CrossEntropyLoss()

    patience_counter, best_val_fold_loss, best_fnr_fold = 0, float("inf"), float("inf")

    malignant_ids = torch.tensor([1], device=DEVICE) if BINARY_CLASSIFICATION else torch.tensor(dx_encoder.transform(malignant_classes), device=DEVICE)
    
    # Checkpoint paths
    fold_checkpoint_dir = os.path.join(latest_run_dir, f"fold_{fold_index+1}", "checkpoints")
    os.makedirs(fold_checkpoint_dir, exist_ok=True)
    last_path = os.path.join(fold_checkpoint_dir, "last.pt")

    # Resume fold if checkpoint exists
    fold_start_epoch = start_epoch if fold_index == start_fold else 0
    if RESUME_TRAINING and os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        fold_start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_fnr = checkpoint.get("best_fnr", float("inf"))
        logging.info(f"✅ Resumed fold {fold_index+1} from {last_path}, starting at epoch {fold_start_epoch}")

    with mlflow.start_run(run_name=f"{DATETIME}_fold_{fold_index+1}", nested=False) as run:
        mlflow.log_params({
            "fold": fold_index+1,
            "batch_size": BATCH_SIZE,
            "num_epoch": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "malignant_boost": malignant_boost
        })

        for epoch in range(fold_start_epoch, NUM_EPOCHS):
            model.train()
            running_loss = 0
            correct, total = 0, 0

            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
            for images, features, dx_labels, dx_type_labels in loop:
                images, features, dx_labels, dx_type_labels = images.to(DEVICE), features.to(DEVICE), dx_labels.to(DEVICE), dx_type_labels.to(DEVICE)

                dx_out, dx_type_out = model(images, features)
                loss = criterion_dx(dx_out, dx_labels) + criterion_dx_type(dx_type_out, dx_type_labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            avg_train_loss = running_loss / len(train_loader)
            logging.info(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Train Loss: {avg_train_loss:.4f}")

            # === Validation ===
            model.eval()
            val_loss, correct_dx, correct_dx_type, total = 0.0, 0, 0, 0
            fn, tp, fp, tn, total_malignant, total_benign = 0, 0, 0, 0, 0, 0

            with torch.no_grad():
                for images, features, dx_labels, dx_type_labels in val_loader:
                    images, features, dx_labels, dx_type_labels = images.to(DEVICE), features.to(DEVICE), dx_labels.to(DEVICE), dx_type_labels.to(DEVICE)
                    dx_out, dx_type_out = model(images, features)
                    loss = criterion_dx(dx_out, dx_labels) + criterion_dx_type(dx_type_out, dx_type_labels)
                    val_loss += loss.item()

                    # Accuracy tracking
                    _, dx_preds = dx_out.max(1)
                    _, dx_type_preds = dx_type_out.max(1)
                    total += dx_labels.size(0)
                    correct_dx += dx_preds.eq(dx_labels).sum().item()
                    correct_dx_type += dx_type_preds.eq(dx_type_labels).sum().item()

                    is_malignant = torch.isin(dx_labels, malignant_ids)
                    pred_malignant = torch.isin(dx_preds, malignant_ids)

                    # Count
                    tp += ((is_malignant) & (pred_malignant)).sum().item()
                    fn += ((is_malignant) & (~pred_malignant)).sum().item()
                    fp += ((~is_malignant) & (pred_malignant)).sum().item()
                    tn += ((~is_malignant) & (~pred_malignant)).sum().item()

                    total_malignant += is_malignant.sum().item()
                    total_benign += (~is_malignant).sum().item()

                avg_val_loss = val_loss / len(val_loader)
                dx_acc = 100.0 * correct_dx / total
                dx_type_acc = 100.0 * correct_dx_type / total
                fnr = fn / total_malignant if total_malignant > 0 else 0.0
                fpr = fp / total_benign if total_benign > 0 else 0.0

                mlflow.log_metric("train_loss", avg_train_loss, step=epoch+1)
                mlflow.log_metric("val_loss", avg_val_loss, step=epoch+1)
                mlflow.log_metric("val_dx_acc", dx_acc, step=epoch+1)
                mlflow.log_metric("val_dx_type_acc", dx_type_acc, step=epoch+1)
                mlflow.log_metric("val_fnr", fnr, step=epoch+1)
                mlflow.log_metric("val_fpr", fpr, step=epoch+1)

                logging.info(f"Validation Loss: {avg_val_loss:.4f}, DX Acc: {dx_acc:.2f}%, DX_TYPE Acc: {dx_type_acc:.2f}%, FNR: {fnr:.4f}, FPR: {fpr}: (FN={fn}, TP={tp}, FP={fp}, TN={tn})")

                checkpoint = {
                    "fold_index": fold_index,
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_fnr": best_fnr
                }

                torch.save(checkpoint, last_path)
                
                best_fnr_fold = min(best_fnr_fold, fnr)
                if avg_val_loss < best_val_fold_loss:
                    best_val_fold_loss = avg_val_loss
                    patience_counter = 0  # reset patience
                else:
                    patience_counter += 1
                print(f"Patient counter: {patience_counter}")

                if EARLY_STOPPING and patience_counter >= PATIENCE:
                    logging.info(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                    break
            
            if best_fnr_fold < best_fnr:
                best_fnr = fnr
                best_path_fnr = os.path.join(fold_checkpoint_dir, "best_fnr.pt")
                torch.save(checkpoint, best_path_fnr)
                mlflow.log_artifact(best_path_fnr)

            if best_val_fold_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_path = os.path.join(fold_checkpoint_dir, "best_val_loss.pt")
                torch.save(checkpoint, best_path)
                mlflow.log_artifact(best_path)

# === Saving Best Model ===
logging.info("\n🔍 Selecting best global model across folds...")

best_global_val_loss = float("inf")
best_global_fnr = float("inf")
best_val_loss_path = None
best_fnr_path = None

for fold in range(NUM_FOLDS):
    fold_checkpoint_dir = os.path.join(EXPERIMENT_PATH, f"fold_{fold}", "checkpoints")

    # Best by val loss
    val_loss_model_path = os.path.join(fold_checkpoint_dir, "best_val_loss.pt")
    if os.path.exists(val_loss_model_path):
        checkpoint = torch.load(val_loss_model_path, map_location="cpu")
        val_loss = checkpoint["best_val_loss"]
        if val_loss < best_global_val_loss:
            best_global_val_loss = val_loss
            best_val_loss_path = val_loss_model_path

    # Best by FNR
    fnr_model_path = os.path.join(fold_checkpoint_dir, "best_fnr.pt")
    if os.path.exists(fnr_model_path):
        checkpoint = torch.load(fnr_model_path, map_location="cpu")
        fnr = checkpoint["best_fnr"]
        if fnr < best_global_fnr:
            best_global_fnr = fnr
            best_fnr_path = fnr_model_path

# Save final models into ./model
os.makedirs(MODEL_OUTPUT_PATH, exist_ok=True)

if best_val_loss_path:
    final_val_loss_path = os.path.join(MODEL_OUTPUT_PATH, f"final_best_val_loss_{DATETIME}.pt")
    shutil.copy(best_val_loss_path, final_val_loss_path)
    logging.info(f"✅ Final best model (val loss) saved to {final_val_loss_path}")

if best_fnr_path:
    final_fnr_path = os.path.join(MODEL_OUTPUT_PATH, f"final_best_fnr_{DATETIME}.pt")
    shutil.copy(best_fnr_path, final_fnr_path)
    logging.info(f"✅ Final best model (FNR) saved to {final_fnr_path}")
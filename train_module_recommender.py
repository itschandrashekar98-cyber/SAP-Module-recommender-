import pandas as pd
import torch
import joblib
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "Dataset.xlsx"
MODEL_DIR = "sap_module_model"
MLB_PATH = "mlb.pkl"
EPOCHS = 10
BATCH_SIZE = 8
MAX_LEN = 80
LR = 5e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# LOAD DATA
# -----------------------------
print("📥 Loading dataset...")
data = pd.read_excel(r"C:/Users/I570796/Downloads/Dataset.xlsx")

# Expect columns:
# Business_Description | SAP_Modules (semicolon separated)

data["SAP_Modules"] = data["SAP_Modules"].apply(
    lambda x: [i.strip() for i in x.split(";")]
)

texts = data["Business_Description"].tolist()

# -----------------------------
# LABEL BINARIZATION
# -----------------------------
mlb = MultiLabelBinarizer()
labels = mlb.fit_transform(data["SAP_Modules"])

print(f"✅ Samples: {len(texts)}")
print(f"✅ Number of SAP modules: {labels.shape[1]}")

# -----------------------------
# TOKENIZER
# -----------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

encodings = tokenizer(
    texts,
    truncation=True,
    padding=True,
    max_length=MAX_LEN
)

# -----------------------------
# DATASET CLASS
# -----------------------------
class SAPDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item

dataset = SAPDataset(encodings, labels)

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(
    dataset, [train_size, test_size]
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# -----------------------------
# MODEL
# -----------------------------
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=labels.shape[1],
    problem_type="multi_label_classification"
)

model.to(DEVICE)

optimizer = AdamW(model.parameters(), lr=LR)

# -----------------------------
# TRAINING
# -----------------------------
print("\n🚀 Starting training...\n")

for epoch in range(EPOCHS):
    model.train()
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for batch in loop:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels_batch = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels_batch
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        loop.set_postfix(loss=loss.item())

# -----------------------------
# EVALUATION
# -----------------------------
print("\n📊 Evaluating model...")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels_batch = batch["labels"].to(DEVICE)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probs = torch.sigmoid(outputs.logits).cpu().numpy()
        all_preds.append(probs)
        all_labels.append(labels_batch.cpu().numpy())

all_preds = np.vstack(all_preds)
all_labels = np.vstack(all_labels)

pred_labels = (all_preds >= 0.5).astype(int)

print("F1 (micro):", f1_score(all_labels, pred_labels, average="micro"))
print("Precision (micro):", precision_score(all_labels, pred_labels, average="micro"))
print("Recall (micro):", recall_score(all_labels, pred_labels, average="micro"))

# -----------------------------
# SAVE MODEL
# -----------------------------
print("\n💾 Saving model artifacts...")

model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
joblib.dump(mlb, MLB_PATH)

print("✅ Training complete")
print(f"📁 Model saved to: {MODEL_DIR}")
print(f"📁 Label binarizer saved to: {MLB_PATH}")

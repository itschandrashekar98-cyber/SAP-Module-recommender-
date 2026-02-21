import os
import torch
import joblib
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# -----------------------------
# LOAD MODEL & ARTIFACTS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "sap_module_model")
MLB_PATH = os.path.join(BASE_DIR, "mlb.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

mlb = joblib.load(MLB_PATH)

# -----------------------------
# MODULE RECOMMENDATION FUNCTION
# -----------------------------
def recommend_modules(text, threshold=0.3, max_len=80):
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).cpu().numpy()[0]

    predicted_indices = [i for i, p in enumerate(probs) if p >= threshold]
    predicted_modules = [mlb.classes_[i] for i in predicted_indices]

    return predicted_modules, probs

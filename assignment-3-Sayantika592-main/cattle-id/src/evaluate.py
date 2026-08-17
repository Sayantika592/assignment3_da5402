import json
import yaml
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from joblib import load
import os
import pandas as pd
import torch
import torchvision
from torchvision import transforms
from PIL import Image
from features import extract_hog
import cv2

TEST = "data/processed/test"

with open("params.yaml") as f:
    params = yaml.safe_load(f)

model_type = params["model"]

y_true = []
y_pred = []

# SVM / MLP
if model_type in ["svm","mlp"]:

    X = []

    for label in sorted(os.listdir(TEST)):

        class_dir = os.path.join(TEST,label)

        for img in sorted(os.listdir(class_dir)):

            path = os.path.join(class_dir,img)

            if model_type == "svm":
                feat = extract_hog(path)

            else:

                img = cv2.imread(path)
                img = cv2.resize(img,(128,128))

                hist = []

                for c in range(3):
                    h = cv2.calcHist([img],[c],None,[32],[0,256])
                    h = cv2.normalize(h,h).flatten()
                    hist.extend(h)

                feat = np.array(hist)

            if feat is None:
                continue

            X.append(feat)
            y_true.append(label)

    X = np.array(X)

    model = load(f"models/{model_type}.joblib")

    y_pred = model.predict(X)

# CNN
elif model_type == "cnn":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485,0.456,0.406],
            std=[0.229,0.224,0.225]
        )
    ])

    with open('models/classes.json') as f:
        classes = json.load(f)

    # SAME MODEL AS TRAINING
    model = torchvision.models.efficientnet_b0(weights=None)

    model.classifier[1] = torch.nn.Linear(
        model.classifier[1].in_features,
        len(classes)
    )

    # Loaded correct weights after training
    model.load_state_dict(torch.load("models/cnn.pth", map_location=device))

    model = model.to(device)
    model.eval()

    for label in classes:

        class_dir = os.path.join(TEST,label)

        for img in sorted(os.listdir(class_dir)):

            path = os.path.join(class_dir,img)

            image = Image.open(path).convert("RGB")
            image = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():

                out = model(image)
                pred = torch.argmax(out,1).item()

            y_true.append(label)
            y_pred.append(classes[pred])


# Metric for evaluation
accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

os.makedirs("metrics",exist_ok=True)

metrics = {
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "micro_f1": float(micro_f1),
    "weighted_f1": float(weighted_f1)
}

with open("metrics/metrics.json", "w") as f:
    json.dump(metrics, f)

# Saved metrics in a CSV file for easier comparison between models using dvc plots
df = pd.DataFrame([{
    "model": model_type,
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "micro_f1": float(micro_f1),
    "weighted_f1": float(weighted_f1)
}])

df.to_csv("metrics/metrics.csv", index=False)

print(macro_f1)
import os
import numpy as np
import yaml
from sklearn.svm import SVC
from joblib import dump
from features import extract_hog

# read parameters
with open("params.yaml") as f:
    params = yaml.safe_load(f)

kernel = params["svm"]["kernel"]

os.makedirs("models", exist_ok=True)

DATA_DIR = params["svm"]["train_data"]

X = []
y = []

for label in sorted(os.listdir(DATA_DIR)):

    class_dir = os.path.join(DATA_DIR, label)

    for img in sorted(os.listdir(class_dir)):

        path = os.path.join(class_dir, img)

        feat = extract_hog(path)

        X.append(feat)
        y.append(label)

X = np.array(X)
y = np.array(y)

# use kernel from params.yaml
model = SVC(
    C=params["svm"]["C"],
    kernel=kernel,
    random_state=params["svm"]["seed"]
)

model.fit(X, y)

dump(model, "models/svm.joblib")
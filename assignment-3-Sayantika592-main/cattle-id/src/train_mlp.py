import os
import cv2
import yaml
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import dump

# Load parameters
with open("params.yaml") as f:
    params = yaml.safe_load(f)

hidden_layers = tuple(params["mlp"]["hidden_layers"])
max_iter = params["mlp"]["max_iter"]
IMG_SIZE = params["mlp"]["image_size"]

DATA_DIR = params["mlp"]["train_data"]

os.makedirs("models", exist_ok=True)

# Feature extractor
def extract_color_histogram(path):

    img = cv2.imread(path)

    if img is None:
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    hist = []

    # compute histogram for each color channel
    for channel in range(3):
        h = cv2.calcHist([img], [channel], None, [32], [0,256])
        h = cv2.normalize(h, h).flatten()
        hist.extend(h)

    return np.array(hist)

# Load dataset
X = []
y = []

for label in sorted(os.listdir(DATA_DIR)):

    class_dir = os.path.join(DATA_DIR, label)

    for img in sorted(os.listdir(class_dir)):

        path = os.path.join(class_dir, img)

        feat = extract_color_histogram(path)

        if feat is None:
            continue

        X.append(feat)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Training samples:", X.shape)

# Build model
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        max_iter=max_iter,
        random_state=params["mlp"]["seed"]
    )
)

# Train
model.fit(X, y)

# Save model
dump(model, "models/mlp.joblib")

print("MLP model saved to models/mlp.joblib")
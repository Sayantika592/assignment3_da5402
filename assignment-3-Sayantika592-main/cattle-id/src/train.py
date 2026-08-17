import yaml
import subprocess

with open("params.yaml") as f:
    params = yaml.safe_load(f)

model = params["model"]

if model == "svm":
    subprocess.run(["python","src/train_svm.py"])

elif model == "mlp":
    subprocess.run(["python","src/train_mlp.py"])

elif model == "cnn":
    subprocess.run(["python","src/train_cnn.py"])
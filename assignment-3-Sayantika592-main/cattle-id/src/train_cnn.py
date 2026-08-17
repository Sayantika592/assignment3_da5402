import torch
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import yaml
import os
import json
import random
import numpy as np

# Parameters loaded from params.yaml
with open("params.yaml") as f:
    params = yaml.safe_load(f)

# Fixed randomness to make it reproducible
seed = params["cnn"]["seed"]

torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

epochs = params["cnn"]["epochs"]
lr = params["cnn"]["learning_rate"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transforms and dataset
train_transform = transforms.Compose([
    transforms.Resize((params["cnn"]["image_size"], params["cnn"]["image_size"])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

dataset = ImageFolder(params["cnn"]["train_data"], train_transform)

loader = DataLoader(
    dataset,
    batch_size = params["cnn"]["batch_size"],
    shuffle=True,
    num_workers=4
)

#Model used: EfficientNet-B0 for transfer learning. All layers are unfrozen to allow fine-tuning on the dataset. The final classifier layer is replaced to match the number of classes in the dataset.
model = torchvision.models.efficientnet_b0(weights="DEFAULT")

for param in model.parameters():
    param.requires_grad = True

model.classifier[1] = torch.nn.Linear(
    model.classifier[1].in_features,
    len(dataset.classes)
)

model = model.to(device)

# Optimizer and loss function
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr,
    weight_decay=1e-4
)

criterion = torch.nn.CrossEntropyLoss()

#Training loop
model.train()

for epoch in range(epochs):

    total_loss = 0

    for imgs, labels in loader:

        imgs = imgs.to(device)
        labels = labels.to(device)

        preds = model(imgs)

        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} Loss: {total_loss:.3f}")

# Saved the model and classes for evaluation
os.makedirs("models", exist_ok=True)

torch.save(model.state_dict(), "models/cnn.pth")

with open("models/classes.json","w") as f:
    json.dump(dataset.classes, f)

# -*- coding: utf-8 -*-


!pip install ftfy regex tqdm
!pip install git+https://github.com/openai/CLIP.git
!pip install torchvision pandas scikit-learn
!pip install umap-learn

import pandas as pd
import os
import random
import requests
import pandas as pd
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics import classification_report, precision_recall_fscore_support, f1_score, confusion_matrix
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import umap
import numpy as np
import seaborn as sns
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv('multimodal_train.tsv', sep='\t')
df = df[['clean_title', 'image_url', '6_way_label']].dropna().reset_index(drop=True)
image_dir = "images"
existing = []
for idx in range(len(df)):
    path = os.path.join(image_dir, f"{idx}.jpg")
    if os.path.exists(path):
        existing.append((idx, path))
keep_idx = [i for i, _ in existing]
df = df.iloc[keep_idx].reset_index(drop=True)
df['local_path'] = [path for _, path in existing]

val_df = pd.read_csv('multimodal_validate.tsv', sep='\t')
val_df = val_df[['clean_title', 'image_url', '6_way_label']].dropna().reset_index(drop=True)
val_image_dir = "validate_image"
existing_val = []
for idx in range(len(val_df)):
    path = os.path.join(val_image_dir, f"{idx}.jpg")
    if os.path.exists(path):
        existing_val.append((idx, path))
keep_val_idx = [i for i, _ in existing_val]
val_df = val_df.iloc[keep_val_idx].reset_index(drop=True)
val_df['local_path'] = [path for _, path in existing_val]

train_df = df

classes = np.unique(train_df['6_way_label'])
weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_df['6_way_label'])
class_weights_tensor = torch.tensor(weights, dtype=torch.float).to("cuda:1" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)

import clip
import torch
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

device = "cuda:1" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

from torch.utils.data import Dataset
from PIL import Image

from PIL import UnidentifiedImageError

def truncate_text(text, max_words=20):
    words = text.split()
    if len(words) > max_words:
        return ' '.join(words[:max_words])
    return text

class FakedditCLIPDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        try:
            image = Image.open(row['local_path']).convert("RGB")
        except Exception as e:
            return self.__getitem__((idx + 1) % len(self.data))

        truncated_text = truncate_text(row['clean_title'], max_words=20)
        text = clip.tokenize([truncated_text]).to(device)
        image = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_feat = model.encode_image(image).squeeze(0)
            text_feat = model.encode_text(text).squeeze(0)

        fused_feat = torch.cat([image_feat, text_feat])
        label = torch.tensor(row['6_way_label'])
        return fused_feat.float(), label


import torch.nn as nn

class CLIPClassifier(nn.Module):
    def __init__(self):
        super(CLIPClassifier, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 6)
        )

    def forward(self, x):
        return self.net(x)

from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch.nn.functional as F

classifier = CLIPClassifier().to(device)
optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-4)

train_dataset = FakedditCLIPDataset(train_df)
val_dataset = FakedditCLIPDataset(val_df)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

train_losses, val_losses = [], []
best_val_loss = float('inf')
for epoch in range(20):
    classifier.train()
    total_loss = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device).float(), labels.to(device)
        outputs = classifier(inputs)
        loss = loss_fn(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_losses.append(total_loss)

    classifier.eval()
    val_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device).float(), labels.to(device)
            outputs = classifier(inputs)
            loss = loss_fn(outputs, labels)
            val_loss += loss.item()
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1} | Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(classifier.state_dict(), "best_clip_classifier.pt")
        print(" Saved best model!")


classifier.load_state_dict(torch.load("best_clip_classifier.pt"))
classifier.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        outputs = classifier(inputs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds))

print("Macro F1 Score:", f1_score(all_labels, all_preds, average='macro'))
print("Micro F1 Score:", f1_score(all_labels, all_preds, average='micro'))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(6), yticklabels=range(6))
plt.xlabel("Predicted")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()


classifier.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        outputs = classifier(inputs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds))

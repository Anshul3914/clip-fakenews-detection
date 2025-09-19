!pip install ftfy regex tqdm
!pip install transformers torchvision scikit-learn pandas matplotlib umap-learn

import os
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
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.manifold import TSNE
import umap
import seaborn as sns
import numpy as np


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
class_weights_tensor = torch.tensor(weights, dtype=torch.float).to("cuda:0" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)


device = "cuda:0" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


class FakedditCrossModalDataset(Dataset):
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

        text = row['clean_title']
        inputs = clip_processor(text=[text], images=image, return_tensors="pt", padding=True, truncation=True,max_length=77).to(device)
        outputs = clip_model(**inputs, output_hidden_states=True)
        text_feats = outputs.text_model_output.last_hidden_state.squeeze(0)
        img_feats = outputs.vision_model_output.last_hidden_state.squeeze(0)
        text_cls = outputs.text_model_output.pooler_output.squeeze(0)
        img_cls = outputs.vision_model_output.pooler_output.squeeze(0)
        fused_cls = torch.cat([img_cls, text_cls])[:1024]
        label = torch.tensor(row['6_way_label'])
        return text_feats.cpu(), img_feats.cpu(), fused_cls.cpu(), label


from torch.nn.utils.rnn import pad_sequence

def custom_collate_fn(batch):
    text_feats, img_feats, fused_cls, labels = zip(*batch)
    padded_text = pad_sequence(text_feats, batch_first=True)
    padded_img = pad_sequence(img_feats, batch_first=True)
    fused_cls = torch.stack(fused_cls)
    labels = torch.tensor(labels)
    return padded_text.to(device), padded_img.to(device), fused_cls.to(device), labels.to(device)

train_loader = DataLoader(FakedditCrossModalDataset(train_df), batch_size=8, shuffle=True, collate_fn=custom_collate_fn)
val_loader = DataLoader(FakedditCrossModalDataset(val_df), batch_size=8, shuffle=False, collate_fn=custom_collate_fn)



class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8):
        super().__init__()
        self.text_to_img = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.img_to_text = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
    def forward(self, text_feats, img_feats):
        text_attn, _ = self.text_to_img(text_feats, img_feats, img_feats)
        img_attn, _ = self.img_to_text(img_feats, text_feats, text_feats)
        return text_attn, img_attn

class CrossModalClassifier(nn.Module):
    def __init__(self, embed_dim=512, num_classes=6):
        super().__init__()
        self.text_proj = nn.Linear(512, embed_dim)
        self.img_proj = nn.Linear(768, embed_dim)
        self.attn = CrossModalAttention(embed_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, text_feats, img_feats):
        text_feats_proj = self.text_proj(text_feats)
        img_feats_proj = self.img_proj(img_feats)
        text_attn, img_attn = self.attn(text_feats_proj, img_feats_proj)
        text_pool = self.pool(text_attn.transpose(1, 2)).squeeze(-1)
        img_pool = self.pool(img_attn.transpose(1, 2)).squeeze(-1)
        fused = torch.cat([text_pool, img_pool], dim=-1)
        return self.classifier(fused)


class BaselineConcatClassifier(nn.Module):
    def __init__(self, input_dim=1024, num_classes=6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, text_feats=None, img_feats=None, fused_cls=None):
        if fused_cls is None:
            if text_feats is not None and img_feats is not None:
                text_cls = text_feats[:, 0, :]
                img_cls = img_feats[:, 0, :]
                fused_cls = torch.cat([img_cls, text_cls], dim=1)
            else:
                raise ValueError("fused_cls is None and fallback CLS tokens unavailable.")
        fused_cls = fused_cls[:, :1024]
        return self.fc(fused_cls)



def train_and_eval(model, train_loader, val_loader, use_cross_attention=True):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    train_losses = []
    for epoch in range(5):
        model.train()
        total_loss = 0
        for text_feats, img_feats, fused_cls, labels in train_loader:
            labels = labels.to(device)
            if use_cross_attention:
                outputs = model(text_feats, img_feats)
            else:
                outputs = model(fused_cls=fused_cls.to(device))
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        train_losses.append(total_loss)
        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

    plt.plot(train_losses)
    plt.title("Training Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.show()

    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for text_feats, img_feats, fused_cls, labels in val_loader:
            labels = labels.to(device)
            if use_cross_attention:
                outputs = model(text_feats, img_feats)
            else:
                outputs = model(fused_cls=fused_cls.to(device))
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.topk(3, dim=1).indices.cpu().numpy())

    print(classification_report(all_labels, all_preds))
    print("Macro F1:", f1_score(all_labels, all_preds, average='macro'))
    print("Micro F1:", f1_score(all_labels, all_preds, average='micro'))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.show()

    correct = sum([label in topk for label, topk in zip(all_labels, all_probs)])
    p_at_3 = correct / len(all_labels)
    print(f"Precision@3: {p_at_3:.4f}")


print("\n--- Baseline Model ---")
baseline_model = BaselineConcatClassifier()
train_and_eval(baseline_model, train_loader, val_loader, use_cross_attention = False)

print("\n--- Cross-Modal Attention Model ---")
crossmodal_model = CrossModalClassifier()
train_and_eval(crossmodal_model, train_loader, val_loader, use_cross_attention=True)


def visualize_embeddings(model, dataset, use_cross_attention=True):
    model.eval()
    embeddings, labels = [], []
    loader = DataLoader(dataset, batch_size=16, collate_fn=custom_collate_fn)
    with torch.no_grad():
        for text_feats, img_feats, fused_cls, label in loader:
            if use_cross_attention:
                text_feats_proj = model.text_proj(text_feats)
                img_feats_proj = model.img_proj(img_feats)
                output = model.attn(text_feats_proj, img_feats_proj)[0]
                pooled = torch.mean(output, dim=1)
            else:
                pooled = fused_cls
            embeddings.append(pooled.cpu())
            labels.extend(label.cpu().numpy())
    features = torch.cat(embeddings).numpy()
    tsne_result = TSNE(n_components=2).fit_transform(features)
    plt.figure(figsize=(10, 6))
    plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.title("t-SNE of Fused Embeddings")
    plt.colorbar(label='Label')
    plt.grid(True)
    plt.show()

visualize_embeddings(crossmodal_model, FakedditCrossModalDataset(val_df), use_cross_attention=True)

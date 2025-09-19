
!pip install ftfy regex tqdm
!pip install transformers torchvision scikit-learn pandas matplotlib umap-learn

import os
import random
import requests
import pandas as pd
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics import classification_report, precision_recall_fscore_support, f1_score
from sklearn.manifold import TSNE
import umap
import numpy as np

df_train = pd.read_csv('multimodal_train.tsv', sep='\t')
df_train = df_train[['clean_title', 'image_url', '6_way_label']].dropna().reset_index(drop=True)
train_image_dir = "images"
existing_train = []
for idx in range(len(df_train)):
    path = os.path.join(train_image_dir, f"{idx}.jpg")
    if os.path.exists(path):
        existing_train.append((idx, path))
keep_train_idx = [i for i, _ in existing_train]
df_train = df_train.iloc[keep_train_idx].reset_index(drop=True)
df_train['local_path'] = [path for _, path in existing_train]
print("Number of training samples:", len(df_train))

df_val = pd.read_csv('multimodal_validate.tsv', sep='\t' )
df_val = df_val[['clean_title', 'image_url', '6_way_label']].dropna().reset_index(drop=True)
val_image_dir = "validate_image"
existing_val = []
for idx in range(len(df_val)):
    path = os.path.join(val_image_dir, f"{idx}.jpg")
    if os.path.exists(path):
        existing_val.append((idx, path))
keep_val_idx = [i for i, _ in existing_val]
df_val = df_val.iloc[keep_val_idx].reset_index(drop=True)
df_val['local_path'] = [path for _, path in existing_val]
print("Number of validation samples:", len(df_val))
if len(df_val) == 0:
    raise ValueError("No valid validation images found in the folder '{}'!".format(val_image_dir))

classes = np.unique(df_train['6_way_label'])
weights = compute_class_weight(class_weight='balanced', classes=classes, y=df_train['6_way_label'])
class_weights_tensor = torch.tensor(weights, dtype=torch.float).to("cuda:0" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)


device = "cuda:1" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


class FakedditContrastiveDataset(Dataset):
    def __init__(self, dataframe):
        self.data = dataframe

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        try:
            image = Image.open(row['local_path']).convert("RGB")
        except (UnidentifiedImageError, OSError) as e:
            return self.__getitem__((idx + 1) % len(self.data))

        text = row['clean_title']
        label = torch.tensor(row['6_way_label'])

        inputs = clip_processor(text=[text],
                                images=image,
                                return_tensors="pt",
                                padding=True,
                                truncation=True,
                                max_length=77).to(device)

        outputs = clip_model(**inputs, output_hidden_states=True)

        img_emb = outputs.image_embeds.squeeze(0)
        txt_emb = outputs.text_embeds.squeeze(0)

        txt_seq = outputs.text_model_output.last_hidden_state.squeeze(0)
        img_seq = outputs.vision_model_output.last_hidden_state.squeeze(0)
        neg_idx = random.randint(0, len(self.data) - 1)
        while neg_idx == idx:
            neg_idx = random.randint(0, len(self.data) - 1)
        neg_row = self.data.iloc[neg_idx]
        neg_text = neg_row['clean_title']
        neg_inputs = clip_processor(text=[neg_text],
                                    images=image,
                                    return_tensors="pt",
                                    padding=True,
                                    truncation=True,
                                    max_length=77).to(device)
        neg_outputs = clip_model(**neg_inputs)
        neg_txt_emb = neg_outputs.text_embeds.squeeze(0)

        return (img_emb.cpu(), txt_emb.cpu(), img_seq.cpu(), txt_seq.cpu(),
                neg_txt_emb.cpu(), label)

def custom_collate_fn(batch):

    img_embs, txt_embs, img_seqs, txt_seqs, neg_txt_embs, labels = zip(*batch)
    img_embs = torch.stack(img_embs)
    txt_embs = torch.stack(txt_embs)
    neg_txt_embs = torch.stack(neg_txt_embs)
    labels = torch.tensor(labels)

    from torch.nn.utils.rnn import pad_sequence
    padded_img_seqs = pad_sequence(img_seqs, batch_first=True)
    padded_txt_seqs = pad_sequence(txt_seqs, batch_first=True)

    return (img_embs.to(device), txt_embs.to(device), padded_img_seqs.to(device),
            padded_txt_seqs.to(device), neg_txt_embs.to(device), labels.to(device))


def contrastive_loss(anchor, pos, neg, temperature=0.07):
    pos_sim = F.cosine_similarity(anchor, pos)
    neg_sim = F.cosine_similarity(anchor, neg)
    logits = torch.stack([pos_sim, neg_sim], dim=1) / temperature
    labels = torch.zeros(anchor.size(0), dtype=torch.long).to(anchor.device)
    return F.cross_entropy(logits, labels)

class CrossModalAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8):
        super().__init__()
        self.text_to_img = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.img_to_text = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
    def forward(self, text_feats, img_feats):
        text_attn, _ = self.text_to_img(text_feats, img_feats, img_feats)
        img_attn, _ = self.img_to_text(img_feats, text_feats, text_feats)
        return text_attn, img_attn

class CLIPContrastiveCrossModalClassifier(nn.Module):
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

    def forward(self, img_seq, txt_seq):

        txt_proj = self.text_proj(txt_seq)
        img_proj = self.img_proj(img_seq)

        txt_attn, img_attn = self.attn(txt_proj, img_proj)

        txt_pool = torch.mean(txt_attn, dim=1)
        img_pool = torch.mean(img_attn, dim=1)
        fused = torch.cat([txt_pool, img_pool], dim=1)
        logits = self.classifier(fused)
        return logits, fused

def train_contrastive_crossmodal_classifier():
    dataset = FakedditContrastiveDataset(df_train)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=custom_collate_fn)
    model = CLIPContrastiveCrossModalClassifier(embed_dim=512, num_classes=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 5
    for epoch in range(num_epochs):
        model.train()
        total_cls_loss = 0
        total_con_loss = 0
        for img_emb, txt_emb, img_seq, txt_seq, neg_txt_emb, labels in dataloader:
            con_loss = contrastive_loss(img_emb, txt_emb, neg_txt_emb)
            logits, _ = model(img_seq, txt_seq)
            cls_loss = F.cross_entropy(logits, labels)
            loss = cls_loss + con_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_cls_loss += cls_loss.item()
            total_con_loss += con_loss.item()
        print(f"Epoch {epoch+1} | Classification Loss: {total_cls_loss:.4f}, Contrastive Loss: {total_con_loss:.4f}")

    return model, dataset

print("\n--- Training CLIP Contrastive + Cross-Modal Attention Classifier ---")
trained_model, contrastive_dataset = train_contrastive_crossmodal_classifier()

def visualize_embeddings():
    dataloader = DataLoader(contrastive_dataset, batch_size=64, shuffle=False, collate_fn=custom_collate_fn)
    image_embs, text_embs, _, _, _, labels = [], [], [], [], [], []
    with torch.no_grad():
        for img_emb, txt_emb, img_seq, txt_seq, neg_txt_emb, lbl in dataloader:
            image_embs.append(img_emb.cpu())
            text_embs.append(txt_emb.cpu())
            labels.append(lbl.cpu())
    image_embs = torch.cat(image_embs).numpy()
    text_embs = torch.cat(text_embs).numpy()
    labels = torch.cat(labels).numpy()

    fused = np.concatenate([image_embs, text_embs], axis=1)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_result = tsne.fit_transform(fused)

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(tsne_result[:, 0], tsne_result[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.title("t-SNE Visualization of CLIP Fused Embeddings")
    plt.colorbar(scatter, label='6-way Label')
    plt.grid(True)
    plt.show()

    reducer = umap.UMAP(n_components=2, random_state=42)
    umap_result = reducer.fit_transform(fused)

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(umap_result[:, 0], umap_result[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.title("UMAP Visualization of CLIP Fused Embeddings")
    plt.colorbar(scatter, label='6-way Label')
    plt.grid(True)
    plt.show()

def analyze_metrics(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for img_emb, txt_emb, img_seq, txt_seq, neg_txt_emb, labels in dataloader:
            logits, _ = model(img_seq, txt_seq)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, labels=range(6))
    print("Per-Class Precision:", precision)
    print("Per-Class Recall:", recall)
    print("Per-Class F1-Score:", f1)
    print("Macro F1:", f1_score(all_labels, all_preds, average='macro'))
    print("Micro F1:", f1_score(all_labels, all_preds, average='micro'))

print("\n--- Visualizing Embedding Separation ---")
visualize_embeddings()

print("\n--- Analyzing Classification Metrics ---")
eval_loader = DataLoader(contrastive_dataset, batch_size=64, collate_fn=custom_collate_fn)
analyze_metrics(trained_model, eval_loader)

#!/usr/bin/env python3
"""
train_full_embedding_bilstm_attention_2000.py

修改说明：
1. 适配垃圾邮件数据集(Spam/Ham)标签体系（ham=0 正常邮件，spam=1 垃圾邮件）
2. 数据清洗：保留全部邮件内容，无邮件头删除（与train-para-2000一致）
3. 数据集采样：随机采样2000条（与train-para-2000一致）
4. 保留原有的BiLSTM + Attention Pooling模型结构不变
"""

# 和 2000-all-hidden-more-hidden-attention-ham.py 相比，得出：注意力机制贡献了一个百分点
# max_length = 128, epochs = 20
'''

Epoch 1/20                                                                                                                                                       
  Train Loss: 0.3902, Train Acc: 0.8031
  Val   Loss: 0.1971, Val   Acc: 0.9250

Epoch 2/20                                                                                                                                                       
  Train Loss: 0.1934, Train Acc: 0.9219
  Val   Loss: 0.1889, Val   Acc: 0.9275

Epoch 3/20                                                                                                                                                       
  Train Loss: 0.1052, Train Acc: 0.9613
  Val   Loss: 0.1725, Val   Acc: 0.9275

Epoch 4/20                                                                                                                                                       
  Train Loss: 0.0567, Train Acc: 0.9806
  Val   Loss: 0.2292, Val   Acc: 0.9250

Epoch 5/20                                                                                                                                                       
  Train Loss: 0.0606, Train Acc: 0.9769
  Val   Loss: 0.1890, Val   Acc: 0.9300

Epoch 6/20                                                                                                                                                       
  Train Loss: 0.0343, Train Acc: 0.9912
  Val   Loss: 0.1577, Val   Acc: 0.9500

Epoch 7/20                                                                                                                                                       
  Train Loss: 0.0175, Train Acc: 0.9938
  Val   Loss: 0.1291, Val   Acc: 0.9575

Epoch 8/20                                                                                                                                                       
  Train Loss: 0.0151, Train Acc: 0.9956
  Val   Loss: 0.2788, Val   Acc: 0.9275

Epoch 9/20                                                                                                                                                       
  Train Loss: 0.0085, Train Acc: 0.9975
  Val   Loss: 0.2243, Val   Acc: 0.9375

Epoch 10/20                                                                                                                                                      
  Train Loss: 0.0031, Train Acc: 1.0000
  Val   Loss: 0.2200, Val   Acc: 0.9500

Epoch 11/20                                                                                                                                                      
  Train Loss: 0.0009, Train Acc: 1.0000
  Val   Loss: 0.1847, Val   Acc: 0.9525

Epoch 12/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.1844, Val   Acc: 0.9550

Epoch 13/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.1863, Val   Acc: 0.9550

Epoch 14/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.1939, Val   Acc: 0.9575

Epoch 15/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1970, Val   Acc: 0.9575

Epoch 16/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2001, Val   Acc: 0.9575

Epoch 17/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2040, Val   Acc: 0.9575

Epoch 18/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2037, Val   Acc: 0.9575

Epoch 19/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2056, Val   Acc: 0.9575

Epoch 20/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2077, Val   Acc: 0.9575

============================================================
📊 最终验证结果
============================================================
A_val Accuracy: 0.9575

分类报告:
              precision    recall  f1-score   support

   正常邮件(ham)       0.97      0.94      0.96       201
  垃圾邮件(spam)       0.94      0.97      0.96       199

    accuracy                           0.96       400
   macro avg       0.96      0.96      0.96       400
weighted avg       0.96      0.96      0.96       400


✓ 完成！
'''

# max_length = 256, epochs = 10
'''
🎯 构造 2000 条随机子集 ...
✓ 子集 A 大小: 2000
✓ A 标签分布:
label
0    1004
1     996
Name: count, dtype: int64

✂️  划分 A_train / A_val ...
✓ A_train 大小: 1600
✓ A_val 大小: 400
✓ A_train 标签分布:
label
0    803
1    797
Name: count, dtype: int64
✓ A_val 标签分布:
label
0    201
1    199
Name: count, dtype: int64

🔄 开始提取 A_train 完整 embedding ...
🔍 提取完整 embedding: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████| 50/50 [00:17<00:00,  2.83it/s]
🔄 开始提取 A_val 完整 embedding ...
🔍 提取完整 embedding: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████| 13/13 [00:04<00:00,  3.03it/s]
✅ 完整 embedding 已缓存到 ./full_emb_bilstm_attention_cache

============================================================
🚀 开始训练 BiLSTM + Attention Pooling 分类器 ...
============================================================

Epoch 1/10                                                                                                                                                       
  Train Loss: 0.3535, Train Acc: 0.8256
  Val   Loss: 0.1590, Val   Acc: 0.9425

Epoch 2/10                                                                                                                                                       
  Train Loss: 0.1444, Train Acc: 0.9450
  Val   Loss: 0.1509, Val   Acc: 0.9375

Epoch 3/10                                                                                                                                                       
  Train Loss: 0.0918, Train Acc: 0.9663
  Val   Loss: 0.1329, Val   Acc: 0.9450

Epoch 4/10                                                                                                                                                       
  Train Loss: 0.0680, Train Acc: 0.9775
  Val   Loss: 0.1388, Val   Acc: 0.9475

Epoch 5/10                                                                                                                                                       
  Train Loss: 0.0377, Train Acc: 0.9875
  Val   Loss: 0.1114, Val   Acc: 0.9650

Epoch 6/10                                                                                                                                                       
  Train Loss: 0.0097, Train Acc: 0.9975
  Val   Loss: 0.1338, Val   Acc: 0.9575

Epoch 7/10                                                                                                                                                       
  Train Loss: 0.0094, Train Acc: 0.9981
  Val   Loss: 0.1917, Val   Acc: 0.9675

Epoch 8/10                                                                                                                                                       
  Train Loss: 0.0014, Train Acc: 1.0000
  Val   Loss: 0.1443, Val   Acc: 0.9625

Epoch 9/10                                                                                                                                                       
  Train Loss: 0.0025, Train Acc: 0.9994
  Val   Loss: 0.1349, Val   Acc: 0.9700

Epoch 10/10                                                                                                                                                      
  Train Loss: 0.0102, Train Acc: 0.9950
  Val   Loss: 0.1565, Val   Acc: 0.9475

============================================================
📊 最终验证结果
============================================================
A_val Accuracy: 0.9700

分类报告:
              precision    recall  f1-score   support

   正常邮件(ham)       0.99      0.95      0.97       201
  垃圾邮件(spam)       0.95      0.99      0.97       199

    accuracy                           0.97       400
   macro avg       0.97      0.97      0.97       400
weighted avg       0.97      0.97      0.97       400

✓ 完成！
'''

# max_length = 256, epochs = 20
'''
Epoch 1/20                                                                                                                                                       
  Train Loss: 0.3535, Train Acc: 0.8256
  Val   Loss: 0.1590, Val   Acc: 0.9425

Epoch 2/20                                                                                                                                                       
  Train Loss: 0.1444, Train Acc: 0.9450
  Val   Loss: 0.1509, Val   Acc: 0.9375

Epoch 3/20                                                                                                                                                       
  Train Loss: 0.0918, Train Acc: 0.9663
  Val   Loss: 0.1329, Val   Acc: 0.9450

Epoch 4/20                                                                                                                                                       
  Train Loss: 0.0680, Train Acc: 0.9775
  Val   Loss: 0.1388, Val   Acc: 0.9475

Epoch 5/20                                                                                                                                                       
  Train Loss: 0.0377, Train Acc: 0.9875
  Val   Loss: 0.1114, Val   Acc: 0.9650

Epoch 6/20                                                                                                                                                       
  Train Loss: 0.0097, Train Acc: 0.9975
  Val   Loss: 0.1338, Val   Acc: 0.9575

Epoch 7/20                                                                                                                                                       
  Train Loss: 0.0094, Train Acc: 0.9981
  Val   Loss: 0.1917, Val   Acc: 0.9675

Epoch 8/20                                                                                                                                                       
  Train Loss: 0.0014, Train Acc: 1.0000
  Val   Loss: 0.1443, Val   Acc: 0.9625

Epoch 9/20                                                                                                                                                       
  Train Loss: 0.0025, Train Acc: 0.9994
  Val   Loss: 0.1349, Val   Acc: 0.9700

Epoch 10/20                                                                                                                                                      
  Train Loss: 0.0102, Train Acc: 0.9950
  Val   Loss: 0.1565, Val   Acc: 0.9475

Epoch 11/20                                                                                                                                                      
  Train Loss: 0.0161, Train Acc: 0.9956
  Val   Loss: 0.1140, Val   Acc: 0.9700

Epoch 12/20                                                                                                                                                      
  Train Loss: 0.0192, Train Acc: 0.9912
  Val   Loss: 0.3791, Val   Acc: 0.9075

Epoch 13/20                                                                                                                                                      
  Train Loss: 0.0200, Train Acc: 0.9925
  Val   Loss: 0.1754, Val   Acc: 0.9450

Epoch 14/20                                                                                                                                                      
  Train Loss: 0.0030, Train Acc: 0.9994
  Val   Loss: 0.1428, Val   Acc: 0.9675

Epoch 15/20                                                                                                                                                      
  Train Loss: 0.0004, Train Acc: 1.0000
  Val   Loss: 0.1657, Val   Acc: 0.9675

Epoch 16/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.1607, Val   Acc: 0.9700

Epoch 17/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1697, Val   Acc: 0.9675

Epoch 18/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1725, Val   Acc: 0.9675

Epoch 19/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1744, Val   Acc: 0.9675

Epoch 20/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1742, Val   Acc: 0.9675

============================================================
📊 最终验证结果
============================================================
A_val Accuracy: 0.9700

分类报告:
              precision    recall  f1-score   support

   正常邮件(ham)       0.99      0.95      0.97       201
  垃圾邮件(spam)       0.95      0.99      0.97       199

    accuracy                           0.97       400
   macro avg       0.97      0.97      0.97       400
weighted avg       0.97      0.97      0.97       400


✓ 完成！
'''

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# =====================================================
# 配置
# =====================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =====================================================
# 数据清洗函数（与train-para-2000保持一致：仅基础清理，不删除邮件头）
# =====================================================
def clean_email_body(text):
    """基础文本清理（保留全部邮件内容，仅规范化空格）"""
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================
# 参数解析
# =====================================================
def parse_args():
    parser = argparse.ArgumentParser(description="完整 embedding + BiLSTM + Attention Pooling 2000条实验（垃圾邮件检测版）")
    parser.add_argument("--data_path", type=str, default="../input/enron-email-dataset/emails.csv")
    parser.add_argument("--cache_dir", type=str, default="./cache_EttinEncoder+BiLSTM+attention")
    parser.add_argument("--model_name", type=str, default="jhu-clsp/ettin-encoder-150m")
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--subset_size", type=int, default=2000)
    parser.add_argument("--val_ratio", type=float, default=0.2)

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)

    return parser.parse_args()

# =====================================================
# 数据集（与train-para-2000一致：随机采样2000条，替代原平衡抽样）
# =====================================================
def build_random_subset(data, subset_size, seed=42):
    """随机采样指定数量的样本（与train-para-2000逻辑一致）"""
    subset = data.sample(n=subset_size, random_state=seed).reset_index(drop=True)
    return subset

# =====================================================
# 数据集类（原结构不变）
# =====================================================
class FullEmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels, lengths):
        self.embeddings = embeddings
        self.labels = labels
        self.lengths = lengths

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "embedding": self.embeddings[idx],   # [L, H]
            "label": self.labels[idx],
            "length": self.lengths[idx]
        }

# =====================================================
# 提取完整 embedding（原逻辑不变）
# =====================================================
@torch.inference_mode()
def extract_full_embeddings(texts, tokenizer, model, device, max_length=128, batch_size=32):
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()

    model.eval()
    use_amp = (device.type == "cuda")

    all_embeddings = []
    all_lengths = []

    num_batches = (len(texts) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(texts), batch_size), total=num_batches, desc="🔍 提取完整 embedding"):
        batch_texts = texts[i:i + batch_size]

        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

        input_ids = encodings["input_ids"].to(device, non_blocking=True)
        attention_mask = encodings["attention_mask"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        hidden = outputs.last_hidden_state.detach().cpu()  # [B, L, H]
        lengths = attention_mask.sum(dim=1).cpu()

        for j in range(hidden.size(0)):
            all_embeddings.append(hidden[j])  # [L, H]
            all_lengths.append(int(lengths[j].item()))

    return all_embeddings, torch.tensor(all_lengths, dtype=torch.long)

# =====================================================
# BiLSTM + Attention Pooling（原模型结构完全不变）
# =====================================================
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        """
        x: [B, L, H]
        lengths: [B]
        """
        device = x.device
        B, L, H = x.shape
        mask = torch.arange(L, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, L]

        scores = self.attn(x).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(~mask, -1e4)

        weights = torch.softmax(scores, dim=1)  # [B, L]
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # [B, H]
        return pooled

class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, input_dim=768, hidden_size=128, num_layers=1, dropout=0.4, num_classes=2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.attn_pool = AttentionPooling(hidden_size * 2)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x, lengths):
        """
        x: [B, L, H]
        lengths: [B]
        """
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (hn, cn) = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # [B, L, 2H]

        feat = self.attn_pool(out, lengths)  # [B, 2H]
        feat = self.layer_norm(feat)
        feat = self.dropout(feat)
        logits = self.fc(feat)
        return logits

# =====================================================
# 训练 / 验证（原逻辑不变）
# =====================================================
def run_epoch(model, loader, optimizer, device, scaler, train=True):
    criterion = nn.CrossEntropyLoss()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    use_amp = (device.type == "cuda")

    if train:
        model.train()
    else:
        model.eval()

    for batch in tqdm(loader, desc="Train" if train else "Eval", leave=False):
        embeddings = batch["embedding"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        lengths = batch["length"].to(device, non_blocking=True)

        if train:
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(embeddings, lengths)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(embeddings, lengths)
                    loss = criterion(logits, labels)

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / max(1, len(loader))
    return avg_loss, acc, all_labels, all_preds

# =====================================================
# 主函数（核心修改：数据加载/标签提取/清洗逻辑）
# =====================================================
def main():
    args = parse_args()

    # 1. 设备（原逻辑不变）
    if args.device:
        device = torch.device(
            args.device if ("cuda" not in args.device or torch.cuda.is_available()) else "cpu"
        )
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ 使用设备: {device}\n")

    # 2. tokenizer / encoder（原逻辑不变）
    print(f"📥 加载 tokenizer 和 encoder: {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    encoder = AutoModel.from_pretrained(args.model_name)
    encoder.to(device)
    encoder.eval()

    # 3. 数据加载（核心修改：适配Spam/Ham标签体系）
    print(f"📂 加载 Enron 垃圾邮件数据集: {args.data_path} ...")
    df = pd.read_csv(args.data_path)

    # 标签提取：与train-para-2000一致（ham=0 正常邮件，spam=1 垃圾邮件）
    df["label"] = df["Spam/Ham"].map({"ham": 0, "spam": 1})

    # 数据清洗：与train-para-2000一致（保留全部邮件内容，仅基础清理）
    data = df[["Message", "label"]].copy()
    print("🧹 基础数据清理（保留全部邮件内容，无邮件头删除）...")
    data["Message"] = data["Message"].apply(clean_email_body)
    data = data[data["Message"].str.len() > 10].dropna()  # 与train-para-2000的长度过滤一致
    print(f"✓ 清洗后数据集大小: {len(data)}\n")

    # 4. 构造子集：与train-para-2000一致（随机采样2000条）
    print("🎯 构造 2000 条随机子集 ...")
    A = build_random_subset(data, args.subset_size, seed=SEED)
    print(f"✓ 子集 A 大小: {len(A)}")
    print(f"✓ A 标签分布:\n{A['label'].value_counts().sort_index()}\n")

    # 5. 划分训练/验证集（原逻辑不变）
    print("✂️  划分 A_train / A_val ...")
    A_train, A_val = train_test_split(
        A,
        test_size=args.val_ratio,
        random_state=SEED,
        stratify=A["label"]
    )

    print(f"✓ A_train 大小: {len(A_train)}")
    print(f"✓ A_val 大小: {len(A_val)}")
    print(f"✓ A_train 标签分布:\n{A_train['label'].value_counts().sort_index()}")
    print(f"✓ A_val 标签分布:\n{A_val['label'].value_counts().sort_index()}\n")

    X_train = A_train["Message"].values  # 列名改为Message（与train-para-2000一致）
    y_train = A_train["label"].values
    X_val = A_val["Message"].values
    y_val = A_val["label"].values

    # 6. 缓存（原逻辑不变）
    os.makedirs(args.cache_dir, exist_ok=True)
    tag = f"{args.model_name.replace('/', '_')}_n{len(A)}_maxlen{args.max_length}"
    train_emb_path = os.path.join(args.cache_dir, f"train_full_emb_{tag}.pt")
    val_emb_path = os.path.join(args.cache_dir, f"val_full_emb_{tag}.pt")
    train_y_path = os.path.join(args.cache_dir, f"train_y_{tag}.pt")
    val_y_path = os.path.join(args.cache_dir, f"val_y_{tag}.pt")
    train_len_path = os.path.join(args.cache_dir, f"train_len_{tag}.pt")
    val_len_path = os.path.join(args.cache_dir, f"val_len_{tag}.pt")

    if all(os.path.exists(p) for p in [train_emb_path, val_emb_path, train_y_path, val_y_path, train_len_path, val_len_path]):
        print("📦 命中缓存，直接加载完整 embedding ...")
        train_embeddings = torch.load(train_emb_path, map_location="cpu")
        val_embeddings = torch.load(val_emb_path, map_location="cpu")
        y_train_t = torch.load(train_y_path, map_location="cpu")
        y_val_t = torch.load(val_y_path, map_location="cpu")
        train_lengths = torch.load(train_len_path, map_location="cpu")
        val_lengths = torch.load(val_len_path, map_location="cpu")
    else:
        print("🔄 开始提取 A_train 完整 embedding ...")
        train_embeddings, train_lengths = extract_full_embeddings(
            X_train, tokenizer, encoder, device,
            max_length=args.max_length,
            batch_size=args.batch_size
        )

        print("🔄 开始提取 A_val 完整 embedding ...")
        val_embeddings, val_lengths = extract_full_embeddings(
            X_val, tokenizer, encoder, device,
            max_length=args.max_length,
            batch_size=args.batch_size
        )

        y_train_t = torch.tensor(y_train, dtype=torch.long)
        y_val_t = torch.tensor(y_val, dtype=torch.long)

        torch.save(train_embeddings, train_emb_path)
        torch.save(val_embeddings, val_emb_path)
        torch.save(y_train_t, train_y_path)
        torch.save(y_val_t, val_y_path)
        torch.save(train_lengths, train_len_path)
        torch.save(val_lengths, val_len_path)

        print(f"✅ 完整 embedding 已缓存到 {args.cache_dir}\n")

    # 7. Dataset / Loader（原逻辑不变）
    train_ds = FullEmbeddingDataset(train_embeddings, y_train_t, train_lengths)
    val_ds = FullEmbeddingDataset(val_embeddings, y_val_t, val_lengths)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # 8. 模型（原结构不变）
    input_dim = train_embeddings[0].shape[-1]
    model = BiLSTMAttentionClassifier(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=2
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    print("=" * 60)
    print("🚀 开始训练 BiLSTM + Attention Pooling 分类器 ...")
    print("=" * 60 + "\n")

    # 9. 训练循环（原逻辑不变）
    best_acc = 0.0
    best_state = None
    best_y_true = None
    best_y_pred = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, optimizer, device, scaler, train=True)
        val_loss, val_acc, y_true, y_pred = run_epoch(model, val_loader, optimizer, device, scaler, train=False)

        print(f"Epoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.4f}\n")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_y_true = y_true
            best_y_pred = y_pred

    if best_state is not None:
        model.load_state_dict(best_state)

    # 10. 最终评估（修改分类报告标签名，与train-para-2000一致）
    print("=" * 60)
    print("📊 最终验证结果")
    print("=" * 60)
    print(f"A_val Accuracy: {best_acc:.4f}\n")
    print("分类报告:")
    print(classification_report(
        best_y_true, best_y_pred,
        target_names=["正常邮件(ham)", "垃圾邮件(spam)"]  # 与train-para-2000一致
    ))

    print("\n✓ 完成！")

if __name__ == "__main__":
    main()
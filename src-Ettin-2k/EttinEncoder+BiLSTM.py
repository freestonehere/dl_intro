#!/usr/bin/env python3
'''
EttinEncoder+Linear.py 虽然冻结了主干，但每个训练 batch 都要重新跑大模型的前向传播；
而这段代码只跑一次大模型，训练时完全脱离大模型，速度差距是数量级的。
'''



"""
train_full_embedding_bilstm_2000.py

目标：
1. 从全量 Enron 邮件中抽取 2000 条平衡子集 A (Spam/Ham 平衡)
2. 划分为 A_train / A_val
3. 提取每条邮件的完整 token-level embedding（last_hidden_state）
4. 用 BiLSTM 作为下游分类器进行训练与验证
5. 不做 CLS pooling / mean pooling

修改说明：
- 按照 train-para-2000 逻辑处理数据：基于 Spam/Ham 打标签，保留完整邮件内容（无邮件头删除）
- 保留原有 embedding 提取和 BiLSTM 分类器逻辑不变
"""



# max_lenth = 128, epochs = 20
'''
📦 命中缓存，直接加载完整 embedding ...
============================================================
🚀 开始训练 BiLSTM 分类器 ...
============================================================

Epoch 1/20                                                                                                                                                       
  Train Loss: 0.4074, Train Acc: 0.7950
  Val   Loss: 0.2032, Val   Acc: 0.9275

Epoch 2/20                                                                                                                                                       
  Train Loss: 0.1393, Train Acc: 0.9450
  Val   Loss: 0.1752, Val   Acc: 0.9300

Epoch 3/20                                                                                                                                                       
  Train Loss: 0.0503, Train Acc: 0.9844
  Val   Loss: 0.2211, Val   Acc: 0.9325

Epoch 4/20                                                                                                                                                       
  Train Loss: 0.0276, Train Acc: 0.9956
  Val   Loss: 0.2330, Val   Acc: 0.9350

Epoch 5/20                                                                                                                                                       
  Train Loss: 0.0156, Train Acc: 0.9962
  Val   Loss: 0.2249, Val   Acc: 0.9450

Epoch 6/20                                                                                                                                                       
  Train Loss: 0.0072, Train Acc: 0.9988
  Val   Loss: 0.3671, Val   Acc: 0.9200

Epoch 7/20                                                                                                                                                       
  Train Loss: 0.0090, Train Acc: 0.9975
  Val   Loss: 0.2307, Val   Acc: 0.9525

Epoch 8/20                                                                                                                                                       
  Train Loss: 0.0020, Train Acc: 0.9994
  Val   Loss: 0.2961, Val   Acc: 0.9300

Epoch 9/20                                                                                                                                                       
  Train Loss: 0.0014, Train Acc: 1.0000
  Val   Loss: 0.2917, Val   Acc: 0.9425

Epoch 10/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.2916, Val   Acc: 0.9475

Epoch 11/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.2988, Val   Acc: 0.9500

Epoch 12/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.3064, Val   Acc: 0.9475

Epoch 13/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.3138, Val   Acc: 0.9475

Epoch 14/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.3182, Val   Acc: 0.9475

Epoch 15/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.3225, Val   Acc: 0.9475

Epoch 16/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.3271, Val   Acc: 0.9475

Epoch 17/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.3306, Val   Acc: 0.9475

Epoch 18/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.3352, Val   Acc: 0.9475

Epoch 19/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.3390, Val   Acc: 0.9475

Epoch 20/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.3425, Val   Acc: 0.9475

============================================================
📊 最终验证结果
============================================================
A_val Accuracy: 0.9525

分类报告:
              precision    recall  f1-score   support

   正常邮件(ham)       0.95      0.95      0.95       200
  垃圾邮件(spam)       0.95      0.95      0.95       200

    accuracy                           0.95       400
   macro avg       0.95      0.95      0.95       400
weighted avg       0.95      0.95      0.95       400

✓ 完成！
'''


# max_length = 256, epochs = 20
'''
Epoch 1/20                                                                                                                                                       
  Train Loss: 0.3767, Train Acc: 0.8100
  Val   Loss: 0.1742, Val   Acc: 0.9250

Epoch 2/20                                                                                                                                                       
  Train Loss: 0.1294, Train Acc: 0.9513
  Val   Loss: 0.2750, Val   Acc: 0.8875

Epoch 3/20                                                                                                                                                       
  Train Loss: 0.0696, Train Acc: 0.9769
  Val   Loss: 0.1826, Val   Acc: 0.9275

Epoch 4/20                                                                                                                                                       
  Train Loss: 0.0340, Train Acc: 0.9900
  Val   Loss: 0.2241, Val   Acc: 0.9300

Epoch 5/20                                                                                                                                                       
  Train Loss: 0.0197, Train Acc: 0.9956
  Val   Loss: 0.1293, Val   Acc: 0.9475

Epoch 6/20                                                                                                                                                       
  Train Loss: 0.0242, Train Acc: 0.9919
  Val   Loss: 0.2348, Val   Acc: 0.9350

Epoch 7/20                                                                                                                                                       
  Train Loss: 0.0089, Train Acc: 0.9981
  Val   Loss: 0.1580, Val   Acc: 0.9575

Epoch 8/20                                                                                                                                                       
  Train Loss: 0.0029, Train Acc: 1.0000
  Val   Loss: 0.1614, Val   Acc: 0.9600

Epoch 9/20                                                                                                                                                       
  Train Loss: 0.0005, Train Acc: 1.0000
  Val   Loss: 0.1798, Val   Acc: 0.9550

Epoch 10/20                                                                                                                                                      
  Train Loss: 0.0002, Train Acc: 1.0000
  Val   Loss: 0.1794, Val   Acc: 0.9575

Epoch 11/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1840, Val   Acc: 0.9575

Epoch 12/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1892, Val   Acc: 0.9575

Epoch 13/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1908, Val   Acc: 0.9575

Epoch 14/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1940, Val   Acc: 0.9575

Epoch 15/20                                                                                                                                                      
  Train Loss: 0.0001, Train Acc: 1.0000
  Val   Loss: 0.1963, Val   Acc: 0.9625

Epoch 16/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.1987, Val   Acc: 0.9625

Epoch 17/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.2022, Val   Acc: 0.9600

Epoch 18/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.2049, Val   Acc: 0.9625

Epoch 19/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.2083, Val   Acc: 0.9625

Epoch 20/20                                                                                                                                                      
  Train Loss: 0.0000, Train Acc: 1.0000
  Val   Loss: 0.2095, Val   Acc: 0.9625

============================================================
📊 最终验证结果
============================================================
A_val Accuracy: 0.9625

分类报告:
              precision    recall  f1-score   support

   正常邮件(ham)       0.97      0.95      0.96       200
  垃圾邮件(spam)       0.96      0.97      0.96       200

    accuracy                           0.96       400
   macro avg       0.96      0.96      0.96       400
weighted avg       0.96      0.96      0.96       400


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
# 文本清理函数（适配 train-para-2000 逻辑：保留全部内容，仅基础清理）
# =====================================================
def clean_email_text(text):
    """基础文本清理（保留全部邮件内容，仅替换多余空格）"""
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================
# 参数解析
# =====================================================
def parse_args():
    parser = argparse.ArgumentParser(description="完整 embedding + BiLSTM 2000条实验 (Spam/Ham 分类)")
    parser.add_argument("--data_path", type=str, default="../input/enron-email-dataset/emails.csv")
    parser.add_argument("--cache_dir", type=str, default="./cache_EttinEncoder+BiLSTM")
    parser.add_argument("--model_name", type=str, default="jhu-clsp/ettin-encoder-150m")
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--subset_size", type=int, default=2000)
    parser.add_argument("--val_ratio", type=float, default=0.2)

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.2)

    return parser.parse_args()

# =====================================================
# 平衡抽样（适配 Spam/Ham 标签）
# =====================================================
def build_balanced_subset(data, subset_size, seed=42):
    half = subset_size // 2
    df0 = data[data["label"] == 0]  # ham 正常邮件
    df1 = data[data["label"] == 1]  # spam 垃圾邮件

    n0 = min(half, len(df0))
    n1 = min(subset_size - n0, len(df1))

    sample0 = df0.sample(n=n0, random_state=seed)
    sample1 = df1.sample(n=n1, random_state=seed)

    A = pd.concat([sample0, sample1]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return A

# =====================================================
# 完整 token embedding 数据集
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
# 提取完整 embedding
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
# 下游 BiLSTM 分类器（完全保留原有逻辑）
# =====================================================
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim=768, hidden_size=256, num_layers=1, dropout=0.2, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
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

        # 双向最后层 hidden state
        # hn shape: [num_layers*2, B, hidden_size]
        forward_last = hn[-2]
        backward_last = hn[-1]
        out = torch.cat([forward_last, backward_last], dim=1)  # [B, 2H]

        out = self.dropout(out)
        logits = self.fc(out)
        return logits

# =====================================================
# 训练 / 验证（完全保留原有逻辑）
# =====================================================
def run_epoch(model, loader, optimizer, device, train=True):
    if train:
        model.train()
    else:
        model.eval()

    criterion = nn.CrossEntropyLoss()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for batch in tqdm(loader, desc="Train" if train else "Eval", leave=False):
        embeddings = batch["embedding"].to(device, non_blocking=True)  # [B, L, H]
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
# 主函数（修改数据加载/标签/清洗逻辑）
# =====================================================
def main():
    args = parse_args()

    # 1. 设备
    if args.device:
        device = torch.device(
            args.device if ("cuda" not in args.device or torch.cuda.is_available()) else "cpu"
        )
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ 使用设备: {device}\n")

    # 2. tokenizer / encoder（保留原有逻辑）
    print(f"📥 加载 tokenizer 和 encoder: {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    encoder = AutoModel.from_pretrained(args.model_name)
    encoder.to(device)
    encoder.eval()

    # 3. 数据加载（适配 train-para-2000 逻辑）
    print(f"📂 加载 Enron 邮件数据集: {args.data_path} ...")
    df = pd.read_csv(args.data_path)
    
    # 关键修改：基于 Spam/Ham 生成标签（替代原有的接收/发送标签）
    df["label"] = df["Spam/Ham"].map({"ham": 0, "spam": 1})

    # 数据处理：保留全部邮件内容，仅做基础清理（无邮件头删除）
    data = df[["Message", "label"]].copy()  # 使用 Message 列（适配 train-para-2000）
    print("🧹 基础数据清理（保留全部邮件内容，无邮件头删除）...")
    data["Message"] = data["Message"].apply(clean_email_text)
    data = data[data["Message"].str.len() > 20].dropna()
    print(f"✓ 清洗后数据集大小: {len(data)}\n")

    # 4. 构造平衡子集 A（Spam/Ham 平衡）
    print("🎯 构造 2000 条平衡子集 A (Spam/Ham) ...")
    A = build_balanced_subset(data, args.subset_size, seed=SEED)
    print(f"✓ 子集 A 大小: {len(A)}")
    print(f"✓ A 标签分布:\n{A['label'].value_counts().sort_index()}\n")

    # 5. 划分训练/验证集（保留原有逻辑）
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

    X_train = A_train["Message"].values
    y_train = A_train["label"].values
    X_val = A_val["Message"].values
    y_val = A_val["label"].values

    # 6. 缓存（保留原有逻辑）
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

    # 7. Dataset / Loader（保留原有逻辑）
    train_ds = FullEmbeddingDataset(train_embeddings, y_train_t, train_lengths)
    val_ds = FullEmbeddingDataset(val_embeddings, y_val_t, val_lengths)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # 8. 分类器（保留原有逻辑）
    input_dim = train_embeddings[0].shape[-1]
    model = BiLSTMClassifier(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=2
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("=" * 60)
    print("🚀 开始训练 BiLSTM 分类器 ...")
    print("=" * 60 + "\n")

    # 9. 训练循环（保留原有逻辑）
    best_acc = 0.0
    best_y_true = []
    best_y_pred = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, optimizer, device, train=True)
        val_loss, val_acc, y_true, y_pred = run_epoch(model, val_loader, optimizer, device, train=False)

        print(f"Epoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.4f}\n")

        if val_acc > best_acc:
            best_acc = val_acc
            best_y_true = y_true
            best_y_pred = y_pred

    # 10. 最终验证结果（修改分类报告标签为 Spam/Ham）
    print("=" * 60)
    print("📊 最终验证结果")
    print("=" * 60)
    print(f"A_val Accuracy: {best_acc:.4f}\n")
    print("分类报告:")
    print(classification_report(
        best_y_true, best_y_pred,
        target_names=["正常邮件(ham)", "垃圾邮件(spam)"]  # 适配 Spam/Ham 标签
    ))

    print("\n✓ 完成！")

if __name__ == "__main__":
    main()
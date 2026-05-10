#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_full_embedding_bilstm_debug.py

功能：
1. 使用 Ettin Encoder 提取 token-level embedding
2. 使用 BiLSTM 做 Spam/Ham 分类
3. 打印：
   - Ettin 模型结构
   - BiLSTM 模型结构
   - 真实样本的数据流动
   - 每一步 tensor shape

核心目标：
观察真实数据如何在：
Text -> Tokenizer -> Ettin -> BiLSTM -> Linear
之间流动
"""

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
# 文本清理
# =====================================================
def clean_email_text(text):
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =====================================================
# 参数
# =====================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_path",
        type=str,
        default="../input/enron-email-dataset/emails.csv"
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./cache_EttinEncoder+BiLSTM"
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="jhu-clsp/ettin-encoder-150m"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None
    )

    parser.add_argument(
        "--subset_size",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=128
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--hidden_size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--num_layers",
        type=int,
        default=1
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2
    )

    return parser.parse_args()

# =====================================================
# 平衡采样
# =====================================================
def build_balanced_subset(data, subset_size, seed=42):

    half = subset_size // 2

    ham_df = data[data["label"] == 0]
    spam_df = data[data["label"] == 1]

    ham_sample = ham_df.sample(
        n=min(half, len(ham_df)),
        random_state=seed
    )

    spam_sample = spam_df.sample(
        n=min(half, len(spam_df)),
        random_state=seed
    )

    result = pd.concat([ham_sample, spam_sample])

    result = result.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    return result

# =====================================================
# Dataset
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
            "embedding": self.embeddings[idx],
            "label": self.labels[idx],
            "length": self.lengths[idx]
        }

# =====================================================
# 提取完整 embedding
# =====================================================
@torch.inference_mode()
def extract_full_embeddings(
    texts,
    tokenizer,
    model,
    device,
    max_length=128,
    batch_size=32
):

    if isinstance(texts, np.ndarray):
        texts = texts.tolist()

    model.eval()

    all_embeddings = []
    all_lengths = []

    num_batches = (len(texts) + batch_size - 1) // batch_size

    for i in tqdm(
        range(0, len(texts), batch_size),
        total=num_batches,
        desc="🔍 提取完整 embedding"
    ):

        batch_texts = texts[i:i + batch_size]

        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state.detach().cpu()

        lengths = attention_mask.sum(dim=1).cpu()

        for j in range(hidden.size(0)):
            all_embeddings.append(hidden[j])
            all_lengths.append(int(lengths[j].item()))

    return all_embeddings, torch.tensor(all_lengths)

# =====================================================
# BiLSTM 分类器
# =====================================================
class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_dim=768,
        hidden_size=256,
        num_layers=1,
        dropout=0.2,
        num_classes=2
    ):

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

        self.fc = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x, lengths):

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, (hn, cn) = self.lstm(packed)

        forward_last = hn[-2]
        backward_last = hn[-1]

        out = torch.cat(
            [forward_last, backward_last],
            dim=1
        )

        out = self.dropout(out)

        logits = self.fc(out)

        return logits

# =====================================================
# 训练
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

    for batch in tqdm(
        loader,
        desc="Train" if train else "Eval",
        leave=False
    ):

        embeddings = batch["embedding"].to(device)
        labels = batch["label"].to(device)
        lengths = batch["length"].to(device)

        if train:
            optimizer.zero_grad()

        logits = model(embeddings, lengths)

        loss = criterion(logits, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)

    avg_loss = total_loss / max(1, len(loader))

    return avg_loss, acc, all_labels, all_preds

# =====================================================
# MAIN
# =====================================================
def main():

    args = parse_args()

    # =================================================
    # DEVICE
    # =================================================
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    print(f"\n✓ 使用设备: {device}\n")

    # =================================================
    # TOKENIZER + ENCODER
    # =================================================
    print(f"📥 加载 Ettin Encoder: {args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    encoder = AutoModel.from_pretrained(args.model_name)

    encoder.to(device)

    encoder.eval()

    # =================================================
    # 打印 Ettin 结构
    # =================================================
    print("\n" + "=" * 80)
    print("📌 Ettin Encoder 结构")
    print("=" * 80)

    print(encoder)

    print("=" * 80 + "\n")

    # =================================================
    # 数据
    # =================================================
    print(f"📂 加载数据集: {args.data_path}")

    df = pd.read_csv(args.data_path)

    df["label"] = df["Spam/Ham"].map({
        "ham": 0,
        "spam": 1
    })

    data = df[["Message", "label"]].copy()

    data["Message"] = data["Message"].apply(
        clean_email_text
    )

    data = data[data["Message"].str.len() > 20]

    data = data.dropna()

    print(f"✓ 清洗后数据量: {len(data)}")

    # =================================================
    # 平衡子集
    # =================================================
    A = build_balanced_subset(
        data,
        args.subset_size,
        seed=SEED
    )

    print(f"\n✓ 平衡子集大小: {len(A)}")

    print(A["label"].value_counts())

    # =================================================
    # 划分
    # =================================================
    A_train, A_val = train_test_split(
        A,
        test_size=args.val_ratio,
        random_state=SEED,
        stratify=A["label"]
    )

    X_train = A_train["Message"].values
    y_train = A_train["label"].values

    X_val = A_val["Message"].values
    y_val = A_val["label"].values

    # =================================================
    # DEBUG: 真实样本 tensor flow
    # =================================================
    print("\n" + "=" * 80)
    print("🔬 DEBUG: 真实样本 Tensor Flow")
    print("=" * 80)

    sample_text = X_train[8]

    sample_label = y_train[8]

    print("\n📧 原始邮件文本（前300字符）:\n")

    print(sample_text[:300])

    print(
        f"\n🏷 标签: {sample_label} "
        f"({'ham' if sample_label == 0 else 'spam'})"
    )

    # -------------------------------------------------
    # TOKENIZER
    # -------------------------------------------------
    print("\n" + "-" * 80)
    print("Step1️⃣ Tokenizer")
    print("-" * 80)

    sample_encoding = tokenizer(
        sample_text,
        truncation=True,
        padding="max_length",
        max_length=args.max_length,
        return_tensors="pt"
    )

    input_ids = sample_encoding["input_ids"]

    attention_mask = sample_encoding["attention_mask"]

    print(f"input_ids shape      : {input_ids.shape}")
    print(f"attention_mask shape : {attention_mask.shape}")

    print("\n前20个 token ids:\n")

    print(input_ids[0][:20])

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids[0][:20]
    )

    print("\n前20个 tokens:\n")

    print(tokens)

    # -------------------------------------------------
    # ENCODER
    # -------------------------------------------------
    print("\n" + "-" * 80)
    print("Step2️⃣ Ettin Encoder")
    print("-" * 80)

    input_ids_gpu = input_ids.to(device)

    attention_mask_gpu = attention_mask.to(device)

    with torch.no_grad():

        outputs = encoder(
            input_ids=input_ids_gpu,
            attention_mask=attention_mask_gpu
        )

    hidden = outputs.last_hidden_state.cpu()

    print(
        f"last_hidden_state shape: "
        f"{hidden.shape}"
    )

    print("\n含义:")

    print("B = batch size")
    print("L = token length")
    print("H = hidden dimension")

    # -------------------------------------------------
    # BILSTM 输入
    # -------------------------------------------------
    print("\n" + "-" * 80)
    print("Step3️⃣ BiLSTM 输入")
    print("-" * 80)

    length = attention_mask.sum(dim=1)

    print(f"真实 token 长度: {length.item()}")

    print(f"BiLSTM 输入 shape: {hidden.shape}")

    # =================================================
    # 分类器
    # =================================================
    input_dim = hidden.shape[-1]

    model = BiLSTMClassifier(
        input_dim=input_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=2
    ).to(device)

    # =================================================
    # 打印 BiLSTM 结构
    # =================================================
    print("\n" + "=" * 80)
    print("📌 BiLSTM 分类器结构")
    print("=" * 80)

    print(model)

    print("=" * 80)

    # -------------------------------------------------
    # BiLSTM 内部
    # -------------------------------------------------
    print("\n" + "-" * 80)
    print("Step4️⃣ BiLSTM 内部 Tensor")
    print("-" * 80)

    x = hidden.to(device)

    packed = nn.utils.rnn.pack_padded_sequence(
        x,
        length.cpu(),
        batch_first=True,
        enforce_sorted=False
    )

    packed_out, (hn, cn) = model.lstm(packed)

    print(f"hn shape: {hn.shape}")

    print(f"cn shape: {cn.shape}")

    print("\n解释:")
    print("[num_layers*directions, B, hidden_size]")

    forward_last = hn[-2]

    backward_last = hn[-1]

    print(f"\nforward_last shape : {forward_last.shape}")

    print(f"backward_last shape: {backward_last.shape}")

    out = torch.cat(
        [forward_last, backward_last],
        dim=1
    )

    print(f"\nconcat 后 shape: {out.shape}")

    # -------------------------------------------------
    # LINEAR
    # -------------------------------------------------
    print("\n" + "-" * 80)
    print("Step5️⃣ Linear 分类层")
    print("-" * 80)

    logits = model.fc(out)

    print(f"logits shape: {logits.shape}")

    probs = torch.softmax(logits, dim=1)

    print(f"\nsoftmax 概率:\n{probs}")

    pred = torch.argmax(probs, dim=1).item()

    print(
        f"\n预测类别: {pred} "
        f"({'ham' if pred == 0 else 'spam'})"
    )

    print("\n" + "=" * 80 + "\n")

    # =================================================
    # 提取 embedding
    # =================================================
    print("🔄 提取训练 embedding")

    train_embeddings, train_lengths = extract_full_embeddings(
        X_train,
        tokenizer,
        encoder,
        device,
        max_length=args.max_length,
        batch_size=args.batch_size
    )

    print("🔄 提取验证 embedding")

    val_embeddings, val_lengths = extract_full_embeddings(
        X_val,
        tokenizer,
        encoder,
        device,
        max_length=args.max_length,
        batch_size=args.batch_size
    )

    y_train_t = torch.tensor(y_train)

    y_val_t = torch.tensor(y_val)

    # =================================================
    # DATALOADER
    # =================================================
    train_ds = FullEmbeddingDataset(
        train_embeddings,
        y_train_t,
        train_lengths
    )

    val_ds = FullEmbeddingDataset(
        val_embeddings,
        y_val_t,
        val_lengths
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False
    )

    # =================================================
    # OPTIMIZER
    # =================================================
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # =================================================
    # TRAIN
    # =================================================
    print("\n" + "=" * 80)
    print("🚀 开始训练")
    print("=" * 80)

    best_acc = 0.0

    best_y_true = []
    best_y_pred = []

    for epoch in range(1, args.epochs + 1):

        train_loss, train_acc, _, _ = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            train=True
        )

        val_loss, val_acc, y_true, y_pred = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            train=False
        )

        print(f"\nEpoch {epoch}/{args.epochs}")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f}"
        )

        print(
            f"Val   Loss: {val_loss:.4f} | "
            f"Val   Acc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_y_true = y_true
            best_y_pred = y_pred

    # =================================================
    # FINAL REPORT
    # =================================================
    print("\n" + "=" * 80)
    print("📊 最终验证结果")
    print("=" * 80)

    print(f"\nBest Accuracy: {best_acc:.4f}\n")

    print(classification_report(
        best_y_true,
        best_y_pred,
        target_names=[
            "正常邮件(ham)",
            "垃圾邮件(spam)"
        ]
    ))

    print("\n✓ 完成！")

# =====================================================
# ENTRY
# =====================================================
if __name__ == "__main__":
    main()
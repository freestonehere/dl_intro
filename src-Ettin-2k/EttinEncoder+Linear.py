#!/usr/bin/env python3
"""
train_enron_linear_probing_cached.py

修改说明：仅使用2000条邮件，划分为训练集和验证集 | 修复缓存冲突
数据处理：适配垃圾邮件数据集(Spam/Ham) | 无邮件头清洗 | 保留原始邮件内容
修改：移除所有进度条 + 保留Train Acc/Val Loss打印
"""
# 预训练模型 encoder + 线性分类头

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# =====================================================
# 配置
# =====================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =====================================================
# 参数解析
# =====================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Ettin 冻结骨干网络极速微调（带缓存）")
    parser.add_argument("--data_path", type=str, default="../input/enron-email-dataset/emails.csv")
    parser.add_argument("--output_dir", type=str, default="./EttinEncoder+Linear-2k")
    parser.add_argument("--cache_dir", type=str, default="./cache_EttinEncoder+Linear")
    parser.add_argument("--model_name", type=str, default="jhu-clsp/ettin-encoder-150m")
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=256)

    parser.add_argument("--limit_train", type=int, default=-1, help="-1 表示全量")
    parser.add_argument("--limit_eval", type=int, default=-1)

    parser.add_argument("--tokenize_batch_size", type=int, default=10000)
    return parser.parse_args()

# =====================================================
# 清理文本并行（可选）
# =====================================================
def normalize_texts(texts):
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()
    return [str(t) for t in texts]

# =====================================================
# 分块预分词 + 缓存
# =====================================================
def build_cache_paths(cache_dir, split_name, model_name, max_length):
    safe_model_name = model_name.replace("/", "_")
    prefix = f"{split_name}_{safe_model_name}_maxlen{max_length}"
    return {
        "input_ids": os.path.join(cache_dir, f"{prefix}_input_ids.pt"),
        "attention_mask": os.path.join(cache_dir, f"{prefix}_attention_mask.pt"),
        "labels": os.path.join(cache_dir, f"{prefix}_labels.pt"),
    }

def tokenize_and_cache(texts, labels, tokenizer, split_name, cache_dir, max_length=256, batch_size=10000):
    os.makedirs(cache_dir, exist_ok=True)
    cache_paths = build_cache_paths(cache_dir, split_name, tokenizer.name_or_path, max_length)

    if all(os.path.exists(p) for p in cache_paths.values()):
        print(f"📦 命中缓存：{split_name} split，直接加载 tokenized tensors ...")
        input_ids = torch.load(cache_paths["input_ids"], map_location="cpu")
        attention_mask = torch.load(cache_paths["attention_mask"], map_location="cpu")
        labels_tensor = torch.load(cache_paths["labels"], map_location="cpu")
        return input_ids, attention_mask, labels_tensor

    print(f"🔄 未命中缓存，开始对 [{split_name}] 进行预分词并缓存...")
    texts = normalize_texts(texts)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    all_input_ids = []
    all_attention_mask = []

    num_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]

        encodings = tokenizer(
            batch_texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )

        all_input_ids.append(encodings["input_ids"].cpu())
        all_attention_mask.append(encodings["attention_mask"].cpu())

    input_ids = torch.cat(all_input_ids, dim=0)
    attention_mask = torch.cat(all_attention_mask, dim=0)

    torch.save(input_ids, cache_paths["input_ids"])
    torch.save(attention_mask, cache_paths["attention_mask"])
    torch.save(labels_tensor, cache_paths["labels"])

    print(f"✅ {split_name} 缓存已保存到 {cache_dir}")
    return input_ids, attention_mask, labels_tensor

# =====================================================
# 主函数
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

    # 2. 加载 tokenizer 和模型
    print(f"📥 加载 tokenizer 和模型: {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    # 3. 冻结主干
    print("\n❄️ 正在冻结主干网络，仅保留分类头可训练...")
    for name, param in model.named_parameters():
        if "classifier" in name or "score" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 总参数量: {total_params:,}")
    print(f"✓ 可训练参数量: {trainable_params:,} ({trainable_params / total_params:.2%})\n")

    model.to(device)

    # 4. 加载数据 + 垃圾邮件标签处理
    print(f"📂 加载 Enron 垃圾邮件数据集: {args.data_path} ...")
    df = pd.read_csv(args.data_path)

    df["label"] = df["Spam/Ham"].map({"ham": 0, "spam": 1})

    data = df[["Message", "label"]].copy()
    print("🧹 基础数据清理（保留全部邮件内容，无邮件头删除）...")
    data["Message"] = data["Message"].str.replace(r"\s+", " ", regex=True).str.strip()
    data = data[data["Message"].str.len() > 10].dropna()
    
    print(f"🔍 从全量数据中随机采样 2000 条邮件...")
    data = data.sample(n=2000, random_state=SEED).reset_index(drop=True)
    
    print(f"✓ 最终数据集大小: {len(data)}\n")

    X = data["Message"].values
    y = data["label"].values

    # 5. 划分训练集/验证集
    print("✂️  分割训练集和验证集...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    if args.limit_train > 0:
        X_train = X_train[:args.limit_train]
        y_train = y_train[:args.limit_train]

    if args.limit_eval > 0:
        X_val = X_val[:args.limit_eval]
        y_val = y_val[:args.limit_eval]

    print(f"✓ 训练集大小: {len(X_train)}")
    print(f"✓ 验证集大小: {len(X_val)}")
    print(f"✓ 训练集标签分布: {np.bincount(y_train)}")
    print(f"✓ 验证集标签分布: {np.bincount(y_val)}\n")

    # 6. 预分词 + 缓存
    train_input_ids, train_masks, train_labels = tokenize_and_cache(
        X_train, y_train, tokenizer, split_name="train_2k", cache_dir=args.cache_dir, max_length=args.max_length
    )
    val_input_ids, val_masks, val_labels = tokenize_and_cache(
        X_val, y_val, tokenizer, split_name="val_2k", cache_dir=args.cache_dir, max_length=args.max_length
    )

    # 7. 数据集 & 加载器
    train_dataset = TensorDataset(train_input_ids, train_masks, train_labels)
    val_dataset = TensorDataset(val_input_ids, val_masks, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    print(f"✓ DataLoader 已创建, 训练集 batches: {len(train_loader)}")
    print(f"✓ DataLoader 已创建, 验证集 batches: {len(val_loader)}\n")

    # 8. 优化器 & 学习率调度
    trainable_params_list = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(trainable_params_list, lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
    )

    # 9. AMP混合精度
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print("=" * 60)
    print("🚀 开始极速训练 (Linear Probing + AMP + Cache) ...")
    print("=" * 60 + "\n")

    best_acc = 0.0
    # 🔥 彻底移除进度条，普通循环
    for epoch in range(1, args.epochs + 1):
        # -------- 训练（保留：统计Train Acc）--------
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for batch in train_loader:
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()
            # 统计训练精度
            preds = torch.argmax(outputs.logits, dim=-1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total

        # -------- 验证（保留：统计Val Loss）--------
        model.eval()
        val_loss = 0.0
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)

                with torch.cuda.amp.autocast(enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss

                val_loss += loss.item()
                preds = torch.argmax(outputs.logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        acc = correct / total if total > 0 else 0.0
        if acc > best_acc:
            best_acc = acc

        # 保留你要求的打印格式
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {avg_val_loss:.4f}, Val   Acc: {acc:.4f}\n")

    # ====================== 最终评估 ======================
    print("=" * 60)
    print("📊 最终验证结果")
    print("=" * 60)
    
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"A_val Accuracy: {acc:.4f}\n")
    print("分类报告:")
    print(classification_report(all_labels, all_preds, target_names=["正常邮件(ham)", "垃圾邮件(spam)"]))

    # 保存模型
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n💾 保存模型到 {args.output_dir} ...")
    model_to_save = model.module if hasattr(model, "module") else model
    model_to_save.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("✓ 完成！")

if __name__ == "__main__":
    main()
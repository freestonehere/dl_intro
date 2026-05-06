import numpy as np
import pandas as pd
import re
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence
from collections import Counter

# 固定随机种子
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# 读取数据
DATA_PATH = "../input/enron-email-dataset/emails.csv"
df = pd.read_csv(DATA_PATH)

# 标签转换：ham=0(正常邮件)，spam=1(垃圾邮件)
df["label"] = df["Spam/Ham"].map({"ham": 0, "spam": 1})
print("标签分布：")
print(df["label"].value_counts())

# 数据处理：无邮件头清洗，仅基础清理
data = df[["Message", "label"]].copy()
data["Message"] = data["Message"].str.replace(r"\s+", " ", regex=True).str.strip()
data = data[data["Message"].str.len() > 10].dropna()

# ===================== 核心：2000条平衡数据（不变） =====================
ham_data = data[data["label"] == 0]
spam_data = data[data["label"] == 1]
ham_sample = ham_data.sample(n=1000, random_state=SEED)
spam_sample = spam_data.sample(n=1000, random_state=SEED)
data = pd.concat([ham_sample, spam_sample]).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"\n采样后数据总量：{len(data)}")
print("采样后标签分布：")
print(data["label"].value_counts())
# ======================================================================

X = data["Message"].values
y = data["label"].values

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

# 文本序列化（完全不变）
VOCAB_SIZE = 20000
MAX_LEN = 100

word_counter = Counter()
for text in X_train:
    word_counter.update(text.lower().split())

vocab = [w for w, c in word_counter.most_common(VOCAB_SIZE-2)]
word_to_idx = {word: i+2 for i, word in enumerate(vocab)}
word_to_idx["<PAD>"] = 0
word_to_idx["<OOV>"] = 1

def text_to_seq(text):
    return [word_to_idx.get(word.lower(), 1) for word in text.split()]

X_train_seq = [torch.tensor(text_to_seq(t)[:MAX_LEN], dtype=torch.long) for t in X_train]
X_test_seq = [torch.tensor(text_to_seq(t)[:MAX_LEN], dtype=torch.long) for t in X_test]

X_train_pad = pad_sequence(X_train_seq, batch_first=True, padding_value=0)
X_test_pad = pad_sequence(X_test_seq, batch_first=True, padding_value=0)
X_train_pad = X_train_pad[:, :MAX_LEN]
X_test_pad = X_test_pad[:, :MAX_LEN]

# BiLSTM模型结构（100%完全不变）
class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, lstm_units=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, lstm_units, bidirectional=True, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(lstm_units*2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        x = self.embedding(x)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        return self.fc(x).squeeze()

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiLSTM(VOCAB_SIZE).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCELoss()

# 数据加载
y_train_t = torch.tensor(y_train, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

train_ds = TensorDataset(X_train_pad, y_train_t)
test_ds = TensorDataset(X_test_pad, y_test_t)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)  # 小batch训练更稳
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

# ===================== 训练逻辑重写：对齐参考代码日志 =====================
EPOCHS = 20  # 改为20轮，和参考代码一致
print("=" * 60)
print("🚀 开始训练 BiLSTM 分类器 ...")
print("=" * 60 + "\n")

best_acc = 0.0
best_y_true = []
best_y_pred = []

# 训练+验证循环（每轮输出完整日志）
for epoch in range(1, EPOCHS + 1):
    # -------- 训练阶段 --------
    model.train()
    train_loss = 0.0
    train_preds = []
    train_labels = []
    
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        pred = model(bx)
        loss = loss_fn(pred, by)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * bx.size(0)
        train_preds.extend((pred > 0.5).cpu().numpy().astype(int))
        train_labels.extend(by.cpu().numpy().astype(int))
    
    # 计算训练集平均loss和精度
    avg_train_loss = train_loss / len(train_ds)
    train_acc = accuracy_score(train_labels, train_preds)

    # -------- 验证阶段 --------
    model.eval()
    val_loss = 0.0
    val_preds = []
    val_labels = []
    
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            pred = model(bx)
            loss = loss_fn(pred, by)
            
            val_loss += loss.item() * bx.size(0)
            val_preds.extend((pred > 0.5).cpu().numpy().astype(int))
            val_labels.extend(by.cpu().numpy().astype(int))
    
    # 计算验证集平均loss和精度
    avg_val_loss = val_loss / len(test_ds)
    val_acc = accuracy_score(val_labels, val_preds)

    # -------- 日志打印（完全对齐你的参考代码格式） --------
    print(f"Epoch {epoch}/{EPOCHS}")
    print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"  Val   Loss: {avg_val_loss:.4f}, Val   Acc: {val_acc:.4f}\n")

    # 保存最优结果
    if val_acc > best_acc:
        best_acc = val_acc
        best_y_true = val_labels
        best_y_pred = val_preds

# ===================== 最终评估（对齐参考代码格式） =====================
print("=" * 60)
print("📊 最终验证结果")
print("=" * 60)
print(f"A_val Accuracy: {best_acc:.4f}\n")
print("分类报告:")
print(classification_report(
    best_y_true, best_y_pred,
    target_names=["正常邮件(ham)", "垃圾邮件(spam)"]
))
print("\n✓ 完成！")
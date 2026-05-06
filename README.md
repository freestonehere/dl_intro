## 一、文件结构
```bash
project/
├── src-Ettin-2k/   # 只选取 2000 条邮件作为 subset，然后在这 2000 条邮件中划分出训练集和测试集
|   └── log-2k/     # 准确率，F1 分数等训练指标在这里
├── src-Ettin-scale # 增大 subset_size，验证模型性能
├── .gitignore
└── README.md
```
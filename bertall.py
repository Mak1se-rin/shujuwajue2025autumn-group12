import pandas as pd
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# =======================
# 1. 数据加载函数
# =======================
def load_csv(file_path):
    df = pd.read_csv(file_path, quotechar='"', header=None, names=['label','title','text'])
    df['label'] = df['label'].map({1:0,2:1})
    df['input_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
    return df

# 读数据
train1 = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/train_part_1.csv")
train2 = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/train_part_2.csv")
dev = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/dev.csv")
test = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/test.csv")

train_df = pd.concat([train1, train2], ignore_index=True)

# =======================
# 🚀 关键：只用 10% 数据（极速提升）
# =======================
train_df = train_df.sample(frac=0.1, random_state=42)

# =======================
# 2. 文本清洗
# =======================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

for df in [train_df, dev, test]:
    df['input_text'] = df['input_text'].apply(clean_text)

# =======================
# 3. Dataset
# =======================
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
MAX_LEN = 64  # 🚀 加速关键

class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=MAX_LEN,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = TextDataset(train_df['input_text'].tolist(), train_df['label'].tolist())
dev_dataset = TextDataset(dev['input_text'].tolist(), dev['label'].tolist())
test_dataset = TextDataset(test['input_text'].tolist(), test['label'].tolist())

# 🚀 batch_size 提升为 32
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
dev_loader = DataLoader(dev_dataset, batch_size=64)
test_loader = DataLoader(test_dataset, batch_size=64)

# =======================
# 4. 模型初始化（DistilBERT 更快）
# =======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(device)
optimizer = AdamW(model.parameters(), lr=2e-5)

# =======================
# 5. 训练函数（带进度显示）
# =======================
def train_epoch(model, data_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    for i, batch in enumerate(data_loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # 训练进度
        if i % 20 == 0:
            print(f"Epoch {epoch} | Step {i}/{len(data_loader)} | Loss={loss.item():.4f}")

    return total_loss / len(data_loader)

# =======================
# 6. 评估函数
# =======================
def evaluate(model, data_loader):
    model.eval()
    all_labels = []
    all_preds = []
    all_logits = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    try:
        auc = roc_auc_score(all_labels, np.array(all_logits)[:, 1])
    except:
        auc = 0.0

    cm = confusion_matrix(all_labels, all_preds)
    return acc, f1, auc, cm

# =======================
# 7. 训练循环（3 轮）
# =======================
EPOCHS = 3
for epoch in range(1, EPOCHS + 1):
    loss = train_epoch(model, train_loader, optimizer, epoch)
    acc, f1, auc, cm = evaluate(model, dev_loader)
    print(f"\nEpoch {epoch}/{EPOCHS} 结束")
    print(f"Loss={loss:.4f}, Dev Acc={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}\n")

# =======================
# 8. 测试集评估
# =======================
acc, f1, auc, cm = evaluate(model, test_loader)
print("Test 集结果：")
print(f"Accuracy={acc:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
print("Confusion Matrix:\n", cm)

# =======================
# 9. 混淆矩阵可视化
# =======================
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Test Confusion Matrix')
plt.colorbar()
plt.xticks([0,1], ['Negative','Positive'])
plt.yticks([0,1], ['Negative','Positive'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i,j], ha='center', va='center', color='red')
plt.show()


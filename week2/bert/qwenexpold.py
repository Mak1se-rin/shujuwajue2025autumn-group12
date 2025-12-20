import pandas as pd
import re
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# =========================
# 1. CUDA 显示
# =========================
torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using CUDA: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
if torch.cuda.is_available():
    print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# =========================
# 2. 数据加载
# =========================
def load_csv(file_path):
    df = pd.read_csv(file_path, quotechar='"', header=None, names=['label','title','text'])
    df['label'] = df['label'].map({1:0,2:1})
    df['input_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
    return df

train1 = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/train_part_1.csv")
train2 = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/train_part_2.csv")
dev = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/dev.csv")
test = load_csv("C:/Users/18721/Desktop/code/exp2/textcnn/data/test.csv")

train_df = pd.concat([train1, train2], ignore_index=True)
train_df = train_df.sample(frac=0.1, random_state=42).reset_index(drop=True)
dev = dev.reset_index(drop=True)
test = test.reset_index(drop=True)

# =========================
# 3. 文本清洗
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

for df in [train_df, dev, test]:
    df['input_text'] = df['input_text'].apply(clean_text)

# =========================
# 4. Tokenizer & Dataset
# =========================
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # 设置 tokenizer pad token

MAX_LEN = 64  # 小显存优化

class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "label": self.labels[idx]}

train_dataset = TextDataset(train_df["input_text"], train_df["label"])
dev_dataset = TextDataset(dev["input_text"], dev["label"])
test_dataset = TextDataset(test["input_text"], test["label"])

# =========================
# 5. 模型 + LoRA
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    num_labels=2,
    device_map="auto",
    torch_dtype=torch.float16
)

# **关键修改：同步模型 pad_token_id**
model.config.pad_token_id = tokenizer.pad_token_id

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(model, lora_config)
optimizer = AdamW(model.parameters(), lr=2e-4)

# =========================
# 6. batch 编码 + padding
# =========================
def encode_batch(batch):
    texts = batch["text"]
    labels = torch.tensor(batch["label"], dtype=torch.long)
    encodings = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    encodings["labels"] = labels
    return encodings

# =========================
# 7. 训练函数
# =========================
def train_epoch(model, loader, optimizer, epoch, accumulation_steps=4):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    progress_bar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for i, batch in enumerate(progress_bar):
        encodings = encode_batch(batch)
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)
        labels = encodings["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / accumulation_steps
        loss.backward()

        if (i+1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        progress_bar.set_postfix({"loss": f"{loss.item()*accumulation_steps:.4f}"})
    return total_loss / len(loader)

# =========================
# 8. 评估函数
# =========================
def evaluate(model, loader):
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for batch in loader:
            encodings = encode_batch(batch)
            input_ids = encodings["input_ids"].to(device)
            attention_mask = encodings["attention_mask"].to(device)
            labels = encodings["labels"].cpu().numpy()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_labels.extend(labels)
            all_preds.extend(preds)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, f1, cm

# =========================
# 9. DataLoader
# =========================
def collate_fn(batch):
    texts = [x["text"] for x in batch]
    labels = [x["label"] for x in batch]
    return {"text": texts, "label": labels}

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
dev_loader = DataLoader(dev_dataset, batch_size=8, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=8, collate_fn=collate_fn)

# =========================
# 10. 训练循环 + 保存模型
# =========================
EPOCHS = 1
best_f1 = 0
save_dir = "./best_qwen_model"
os.makedirs(save_dir, exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    loss = train_epoch(model, train_loader, optimizer, epoch, accumulation_steps=4)
    acc, f1, cm = evaluate(model, dev_loader)
    print(f"\nEpoch {epoch}/{EPOCHS} - Loss={loss:.4f} | Dev Acc={acc:.4f} | F1={f1:.4f}")
    print(cm)
    if f1 > best_f1:
        best_f1 = f1
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print(f"✅ Saved best model to {save_dir}")

# =========================
# 11. 测试集评估 + 可视化
# =========================
acc, f1, cm = evaluate(model, test_loader)
print("\nTest 集结果：")
print(f"Accuracy={acc:.4f}, F1={f1:.4f}")
print("Confusion Matrix:\n", cm)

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
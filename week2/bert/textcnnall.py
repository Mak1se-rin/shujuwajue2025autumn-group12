import csv
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.metrics import accuracy_score
from tqdm import tqdm   # 训练进度条

# ============================================
# 1. 数据加载
# ============================================

def load_dataset(path):
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            label = int(row[0])
            title = row[1]
            content = row[2]
            text = title + " " + content
            texts.append(text)
            labels.append(label)
    return texts, labels


# ============================================
# 2. 文本清洗 + tokenizer
# ============================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fa5!?,.;:' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    return text.split()


# ============================================
# 3. 构建词表
# ============================================

def build_vocab(texts, min_freq=2):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(clean_text(text)))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


# ============================================
# 4. Dataset
# ============================================

class CommentDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.vocab = vocab
        self.max_len = max_len
        self.labels = [l - 1 for l in labels]  # 1,2 → 0,1
        self.tokens_list = [tokenize(clean_text(t)) for t in texts]

    def encode(self, tokens):
        ids = [self.vocab.get(t, self.vocab["<UNK>"]) for t in tokens]
        ids = ids[:self.max_len]
        ids += [self.vocab["<PAD>"]] * (self.max_len - len(ids))
        return torch.tensor(ids)

    def __len__(self):
        return len(self.tokens_list)

    def __getitem__(self, idx):
        x = self.encode(self.tokens_list[idx])
        y = self.labels[idx]
        return x, torch.tensor(y)


# ============================================
# 5. TextCNN 模型
# ============================================

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, class_num=2,
                 kernel_sizes=[3, 5], num_filters=100):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embed_dim))
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(len(kernel_sizes) * num_filters, class_num)

    def forward(self, x):
        x = self.embedding(x)
        x = x.unsqueeze(1)

        conv_outs = []
        for conv in self.convs:
            c = F.relu(conv(x)).squeeze(3)
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outs.append(p)

        out = torch.cat(conv_outs, dim=1)
        out = self.dropout(out)
        return self.fc(out)


# ============================================
# 6. 训练与评估（无绘图）
# ============================================

def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            preds.extend(pred.cpu().tolist())
            trues.extend(y.cpu().tolist())
    return accuracy_score(trues, preds)


def train_model(model, train_loader, dev_loader, lr=1e-3, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        # tqdm 训练进度条
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", ncols=100)

        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        dev_acc = evaluate(model, dev_loader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f} - Dev Acc: {dev_acc:.4f}")

        if dev_acc > best_acc:
            best_acc = dev_acc
            torch.save(model.state_dict(), "best_textcnn.pt")
            print("✔ 保存最佳模型")

    print(f"训练结束，最佳Dev准确率: {best_acc:.4f}")


# ============================================
# 7. 主程序入口
# ============================================

if __name__ == "__main__":

    data_dir = "C:/Users/18721/Desktop/code/exp2/textcnn/data/"

    train1_texts, train1_labels = load_dataset(data_dir + "train_part_1.csv")
    train2_texts, train2_labels = load_dataset(data_dir + "train_part_2.csv")
    dev_texts, dev_labels = load_dataset(data_dir + "dev.csv")
    test_texts, test_labels = load_dataset(data_dir + "test.csv")

    # 只使用 10% 训练数据
    train_texts_total = train1_texts + train2_texts
    train_labels_total = train1_labels + train2_labels

    total = len(train_texts_total)
    use_num = max(1, int(total * 0.1))
    print(f"Using {use_num}/{total} samples (10%) for training.")

    train_texts = train_texts_total[:use_num]
    train_labels = train_labels_total[:use_num]

    # 构建词表
    vocab = build_vocab(train_texts)
    print("Vocab size:", len(vocab))

    # 构建数据集
    train_dataset = CommentDataset(train_texts, train_labels, vocab)
    dev_dataset = CommentDataset(dev_texts, dev_labels, vocab)
    test_dataset = CommentDataset(test_texts, test_labels, vocab)

    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # 模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TextCNN(vocab_size=len(vocab)).to(device)

    # 训练（无绘图）
    train_model(model, train_loader, dev_loader)

    # 测试
    model.load_state_dict(torch.load("best_textcnn.pt"))
    test_acc = evaluate(model, test_loader)
    print("Test Accuracy:", test_acc)


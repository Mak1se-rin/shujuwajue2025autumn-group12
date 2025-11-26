import pandas as pd
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import re
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# 下载必要的 NLTK 资源
nltk.download("punkt")
nltk.download("punkt_tab")

# ======================
# 1. 文本预处理
# ======================
def preprocess_text(text):
    """安全文本预处理：自动处理 NaN + 清洗 + 分词"""
    if not isinstance(text, str):
        return []

    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return word_tokenize(text)

# ======================
# 2. 读取并预处理 CSV
# ======================
def load_dataset(file_paths):
    """支持单个或多个 CSV 文件"""
    if isinstance(file_paths, str):
        file_paths = [file_paths]

    dfs = []
    for fp in file_paths:
        print(f"正在读取: {fp}")
        df = pd.read_csv(fp, low_memory=False)
        dfs.append(df)

    df_total = pd.concat(dfs, ignore_index=True)

    cols = df_total.columns.tolist()
    text1 = cols[1]
    text2 = cols[2]

    print(f"使用列合并文本: {text1} + {text2}")

    df_total["text"] = (
        df_total[text1].astype(str) + " " + df_total[text2].astype(str)
    )

    print("正在分词（可能需要几秒）...")
    corpus = [preprocess_text(t) for t in df_total["text"]]
    print("分词完成！")

    labels = df_total.iloc[:, 0].values  
    return corpus, labels

# ======================
# 3. 训练 Word2Vec
# ======================
def train_word2vec(corpus):
    print("开始训练 Word2Vec 模型...")

    model = Word2Vec(
        sentences=corpus,
        vector_size=100,
        window=5,
        min_count=5,
        workers=4
    )

    print("Word2Vec 模型训练完成！")
    return model

# ======================
# 4. 文档向量
# ======================
def build_document_vectors(corpus, model):
    print("正在生成文档向量...")

    doc_vectors = []
    for tokens in corpus:
        vectors = [model.wv[w] for w in tokens if w in model.wv]
        if vectors:
            doc_vectors.append(np.mean(vectors, axis=0))
        else:
            doc_vectors.append(np.zeros(model.vector_size))

    print("文档向量生成完成！")
    return np.array(doc_vectors)

# ======================
# 5. t-SNE 可视化
# ======================
def visualize_word2vec(model):
    print("\n正在准备可视化 200 个常用词...")

    words = model.wv.index_to_key[:200]   # 取最常用的 200 个词
    vectors = np.array([model.wv[w] for w in words])

    print("正在执行 t-SNE（可能需要 5–10 秒）...")
    tsne = TSNE(n_components=2, learning_rate='auto', init='random', perplexity=30)
    points = tsne.fit_transform(vectors)

    plt.figure(figsize=(16, 12))
    plt.scatter(points[:, 0], points[:, 1], s=30)

    for i, word in enumerate(words):
        plt.annotate(word, xy=(points[i, 0], points[i, 1]))

    plt.title("Word2Vec 词向量可视化 (t-SNE)")
    plt.xlabel("TSNE Dim 1")
    plt.ylabel("TSNE Dim 2")
    plt.show()

# ======================
# 6. 主程序
# ======================
def main():

    # ================ 修改这里即可 =================
    dataset_paths = [
        r"C:/Users/18721/Desktop/code/amazon-reviews/train_part_1.csv",
        r"C:/Users/18721/Desktop/code/amazon-reviews/train_part_2.csv",
    ]
    # ================================================

    corpus, labels = load_dataset(dataset_paths)

    model = train_word2vec(corpus)

    X = build_document_vectors(corpus, model)
    y = labels

    print("\n====== 最终结果 ======")
    print("文档向量形状:", X.shape)
    print("标签形状:", y.shape)

    model.save("amazon_word2vec.model")
    print("\n模型已保存为 amazon_word2vec.model")

    # 自动可视化
    visualize_word2vec(model)


if __name__ == "__main__":
    main()

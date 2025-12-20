import pandas as pd
import numpy as np
import random
import networkx as nx
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ======================================================
# 1. Alias Sampling（别名采样法）
# ======================================================
def alias_setup(probs):
    K = len(probs)
    q = np.zeros(K)
    J = np.zeros(K, dtype=np.int32)

    probs = np.array(probs) * K
    small, large = [], []

    for i, p in enumerate(probs):
        if p < 1.0:
            small.append(i)
        else:
            large.append(i)

    while small and large:
        s = small.pop()
        l = large.pop()

        q[s] = probs[s]
        J[s] = l

        probs[l] = probs[l] - (1.0 - probs[s])
        if probs[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    for last in small + large:
        q[last] = 1.0
        J[last] = last

    return J, q


def alias_draw(J, q):
    K = len(J)
    i = int(np.floor(np.random.rand() * K))
    return i if np.random.rand() < q[i] else J[i]


# ======================================================
# 2. Node2Vec（纯 Python 版本）
# ======================================================
class Node2Vec:
    def __init__(self, graph, p=1, q=1, walk_length=20, num_walks=20):
        self.G = graph
        self.p = p
        self.q = q
        self.walk_length = walk_length
        self.num_walks = num_walks

        self.alias_nodes = {}
        self.alias_edges = {}

        self.preprocess_transition_probs()

    def preprocess_transition_probs(self):
        G = self.G

        for node in G.nodes():
            probs = [G[node][nbr].get("weight", 1.0) for nbr in G.neighbors(node)]
            probs = np.array(probs) / np.sum(probs)
            self.alias_nodes[node] = alias_setup(probs)

        for edge in G.edges():
            self.alias_edges[edge] = self.get_alias_edge(edge[0], edge[1])
            self.alias_edges[(edge[1], edge[0])] = self.get_alias_edge(edge[1], edge[0])

    def get_alias_edge(self, src, dst):
        G = self.G
        p, q = self.p, self.q
        probs = []

        for nbr in G.neighbors(dst):
            if nbr == src:
                bias = 1 / p
            elif G.has_edge(nbr, src):
                bias = 1
            else:
                bias = 1 / q

            weight = G[dst][nbr].get("weight", 1.0)
            probs.append(bias * weight)

        probs = np.array(probs) / np.sum(probs)
        return alias_setup(probs)

    def random_walk(self, start):
        G = self.G
        walk = [start]

        while len(walk) < self.walk_length:
            curr = walk[-1]
            neighbors = list(G.neighbors(curr))
            if not neighbors:
                break

            if len(walk) == 1:
                J, q = self.alias_nodes[curr]
                idx = alias_draw(J, q)
                walk.append(neighbors[idx])
            else:
                prev = walk[-2]
                J, q = self.alias_edges[(prev, curr)]
                idx = alias_draw(J, q)
                walk.append(neighbors[idx])

        return walk

    def generate_walks(self):
        walks = []
        nodes = list(self.G.nodes())

        for _ in range(self.num_walks):
            random.shuffle(nodes)
            for n in nodes:
                walks.append(self.random_walk(n))

        return walks

    def fit(self, dimensions=128, window=10, workers=4):
        walks = self.generate_walks()
        walks = [[str(node) for node in walk] for walk in walks]

        model = Word2Vec(
            walks,
            vector_size=dimensions,
            window=window,
            sg=1,
            workers=workers,
            min_count=1
        )

        return model


# ======================================================
# 3. 读取 postings.csv 并构建 top-K 相似图
# ======================================================
print("读取 CSV ...")
df = pd.read_csv(r"C:\Users\18721\Desktop\code\postings.csv", low_memory=False)

df["text"] = (
    df["title"].astype(str) + " " +
    df["skills_desc"].astype(str) + " " +
    df["description"].astype(str)
)

df = df[["job_id", "text"]].dropna()
job_ids = df["job_id"].astype(str).tolist()

print("计算 TF-IDF（稀疏矩阵） ...")
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["text"])

# ------------ Top-K 相似职位（不会爆内存） ------------
from sklearn.neighbors import NearestNeighbors

print("使用 NearestNeighbors 查找 Top-K 相似职位 ...")

K = 20
nn = NearestNeighbors(n_neighbors=K+1, metric="cosine", n_jobs=-1)
nn.fit(tfidf_matrix)

distances, indices = nn.kneighbors(tfidf_matrix)

# 构图
G = nx.Graph()

for i, neighbors in enumerate(indices):
    for k, j in enumerate(neighbors):
        if j == i:
            continue     # 跳过自己
        sim = 1 - distances[i][k]  # cosine 距离 → 相似度

        if sim > 0:
            G.add_edge(job_ids[i], job_ids[j], weight=float(sim))

print("图构建完成")
print("节点数:", G.number_of_nodes())
print("边数:", G.number_of_edges())



# ======================================================
# 4. Node2Vec 训练
# ======================================================
print("训练 Node2Vec ...")
n2v = Node2Vec(G, p=1, q=1, walk_length=20, num_walks=50)
model = n2v.fit(dimensions=128)
print("Node2Vec 完成！")


# ======================================================
# 5. 找相似职位
# ======================================================
def find_similar_jobs(job_id, topn=10):
    job_id = str(job_id)
    if job_id not in model.wv:
        print("job_id 不在图中")
        return

    print(f"\n与职位 {job_id} 最相似的职位：")
    sims = model.wv.most_similar(job_id, topn=topn)
    for j, score in sims:
        print(f"Job {j:>10s}   相似度: {score:.4f}")


example_job = job_ids[0]
find_similar_jobs(example_job)

print("\n全部完成！")



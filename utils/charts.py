import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Cosine Similarity Chart
# ============================================================

def plot_cosine_similarity(names, scores):

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(names, scores)

    ax.set_xlabel("Cosine Similarity")

    ax.set_title("Exam Similarity Scores")

    return fig


# ============================================================
# N-gram Frequency Chart
# ============================================================

def plot_ngram_frequency(ngram_counts, title):

    fig, ax = plt.subplots(figsize=(10, 5))

    names = list(ngram_counts.keys())

    values = list(ngram_counts.values())

    ax.bar(names, values)

    ax.set_title(title)

    ax.tick_params(axis='x', rotation=45)

    return fig


# ============================================================
# Embedding Heatmap
# ============================================================

def plot_embedding_heatmap(names, embeddings):

    if len(embeddings) == 0:

        fig, ax = plt.subplots()

        ax.text(0.5, 0.5, "Build knowledge base first",
                ha='center', va='center')

        return fig

    similarity_matrix = cosine_similarity(embeddings)

    fig, ax = plt.subplots(figsize=(8, 6))

    heatmap = ax.imshow(similarity_matrix)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))

    ax.set_xticklabels(names, rotation=90)
    ax.set_yticklabels(names)

    fig.colorbar(heatmap)

    ax.set_title("Embedding Cosine Similarity Heatmap")

    return fig
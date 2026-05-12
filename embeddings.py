import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# Load Model
# ============================================================

print("=" * 60)
print("Loading SentenceTransformer Model...")
print("=" * 60)

model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================================================
# Sample Exam Descriptions
# ============================================================

exam_texts = [
    "UPSC Civil Services exam for IAS IPS IFS officers",
    "SSC CGL recruitment for central government jobs",
    "IBPS PO banking recruitment exam",
    "GATE engineering entrance exam for PSU jobs",
    "RRB NTPC railway recruitment examination",
]

exam_names = [
    "UPSC",
    "SSC CGL",
    "IBPS PO",
    "GATE",
    "RRB NTPC",
]

# ============================================================
# Generate Embeddings
# ============================================================

print("\nGenerating embeddings...")

embeddings = model.encode(exam_texts)

print("\n" + "=" * 60)
print("EMBEDDING SHAPE")
print("=" * 60)

print(embeddings.shape)

# ============================================================
# Cosine Similarity Matrix
# ============================================================

similarity_matrix = cosine_similarity(embeddings)

print("\n" + "=" * 60)
print("COSINE SIMILARITY MATRIX")
print("=" * 60)

df = pd.DataFrame(
    similarity_matrix,
    index=exam_names,
    columns=exam_names
)

print(df.round(3))

# ============================================================
# Query Example
# ============================================================

query = "government engineering PSU jobs"

print("\n" + "=" * 60)
print("QUERY")
print("=" * 60)

print(query)

query_embedding = model.encode([query])

query_similarity = cosine_similarity(
    query_embedding,
    embeddings
)[0]

# ============================================================
# Ranking Results
# ============================================================

results = list(zip(exam_names, query_similarity))

results.sort(key=lambda x: x[1], reverse=True)

print("\n" + "=" * 60)
print("SEMANTIC SEARCH RESULTS")
print("=" * 60)

for rank, (name, score) in enumerate(results, start=1):

    print(f"{rank}. {name}")
    print(f"   Similarity Score : {score:.4f}")
    print()

# ============================================================
# Conclusion
# ============================================================

print("=" * 60)
print("UNIT III COMPLETED")
print("=" * 60)

print("""
Implemented:
1. Sentence Embeddings
2. Vector Representation
3. Cosine Similarity
4. Semantic Search
5. Ranking System
""")
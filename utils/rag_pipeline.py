import os
import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from utils.llm_helper import generate_exam_response, generate_roadmap_response

# ============================================================
# Globals
# ============================================================

model = SentenceTransformer("all-MiniLM-L6-v2")

INDEX = None
EXAMS_DF = None
EMBEDDINGS = None
INDEX_READY = False


# ============================================================
# Build FAISS Index
# ============================================================

def build_index(progress_callback=None):

    global INDEX, EXAMS_DF, EMBEDDINGS, INDEX_READY

    dataset_path = "dataset/govt_exam_dataset.csv"

    if not os.path.exists(dataset_path):
        return "❌ Dataset not found"

    if progress_callback:
        progress_callback(0.1, "Loading dataset...")

    df = pd.read_csv(dataset_path)

    EXAMS_DF = df

    # Combine important columns
    combined_text = (
        df["exam_name"].astype(str) + " " +
        df["exam_category"].astype(str) + " " +
        df["min_qualification_required"].astype(str) + " " +
        df["eligible_streams"].astype(str) + " " +
        df["description"].astype(str)
    ).tolist()

    if progress_callback:
        progress_callback(0.4, "Generating embeddings...")

    embeddings = model.encode(combined_text, show_progress_bar=False)

    EMBEDDINGS = embeddings

    embeddings = np.array(embeddings).astype("float32")

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    if progress_callback:
        progress_callback(0.7, "Building FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    INDEX = index
    INDEX_READY = True

    if progress_callback:
        progress_callback(1.0, "Completed")

    return "✅ Knowledge Base Built Successfully"


# ============================================================
# Check if index ready
# ============================================================

def is_ready():
    return INDEX_READY


# ============================================================
# Retrieve exams
# ============================================================

def retrieve_relevant_exams(profile, top_k=6):

    global INDEX, EXAMS_DF, EMBEDDINGS

    query = f"""
    Age: {profile['age']}
    Qualification: {profile['qualification']}
    Stream: {profile['stream']}
    Goal: {profile['goal']}
    Category: {profile['category']}
    """

    query_embedding = model.encode([query])

    query_embedding = np.array(query_embedding).astype("float32")

    faiss.normalize_L2(query_embedding)

    scores, indices = INDEX.search(query_embedding, top_k)

    retrieved_docs = []

    similarity_scores = []

    for idx, score in zip(indices[0], scores[0]):

        row = EXAMS_DF.iloc[idx].to_dict()

        retrieved_docs.append(row)

        similarity_scores.append(float(score))

    return retrieved_docs, similarity_scores


# ============================================================
# Main RAG Function
# ============================================================

def rag_exam_finder(profile):

    if not INDEX_READY:
        raise RuntimeError("Knowledge base not built")

    retrieved_docs, scores = retrieve_relevant_exams(profile)

    response = generate_exam_response(profile, retrieved_docs)

    return response, retrieved_docs, scores


# ============================================================
# Roadmap Generator
# ============================================================

def rag_roadmap(profile, target_exam):

    if not INDEX_READY:
        raise RuntimeError("Knowledge base not built")

    retrieved_docs, _ = retrieve_relevant_exams(profile)

    response = generate_roadmap_response(
        profile,
        target_exam,
        retrieved_docs
    )

    return response


# ============================================================
# Helpers
# ============================================================

def get_all_exam_names():

    global EXAMS_DF

    if EXAMS_DF is None:
        return []

    return EXAMS_DF["exam_name"].tolist()


def get_embeddings_sample():

    global EXAMS_DF, EMBEDDINGS

    if EXAMS_DF is None or EMBEDDINGS is None:
        return [], np.array([])

    names = EXAMS_DF["exam_name"].tolist()[:10]

    embs = EMBEDDINGS[:10]

    return names, embs


def get_all_exams_df():

    global EXAMS_DF

    if EXAMS_DF is None:
        return pd.DataFrame()

    return EXAMS_DF
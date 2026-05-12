import re
import string
from collections import Counter

import nltk

# Download required resources
nltk.download("punkt")
nltk.download("stopwords")

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.util import ngrams

# ============================================================
# Sample Text
# ============================================================

text = """
UPSC Civil Services Examination is conducted by the Union Public Service Commission.
SSC CGL is one of the most popular central government recruitment exams in India.
IBPS PO recruits probationary officers for public sector banks.
GATE examination helps engineering students get PSU jobs and M.Tech admissions.
"""

# ============================================================
# Step 1 — Sentence Tokenization
# ============================================================

sentences = sent_tokenize(text)

print("\n" + "=" * 60)
print("SENTENCE TOKENIZATION")
print("=" * 60)

for i, sentence in enumerate(sentences, start=1):
    print(f"{i}. {sentence}")

# ============================================================
# Step 2 — Word Tokenization
# ============================================================

words = word_tokenize(text)

print("\n" + "=" * 60)
print("WORD TOKENIZATION")
print("=" * 60)

print(words)

# ============================================================
# Step 3 — Text Cleaning
# ============================================================

text = text.lower()

text = re.sub(r"\(.*?\)", "", text)

text = text.translate(str.maketrans("", "", string.punctuation))

text = re.sub(r"\s+", " ", text).strip()

cleaned_words = word_tokenize(text)

print("\n" + "=" * 60)
print("TEXT CLEANING")
print("=" * 60)

print(cleaned_words)

# ============================================================
# Step 4 — Stopword Removal
# ============================================================

stop_words = set(stopwords.words("english"))

filtered_words = [
    word for word in cleaned_words
    if word not in stop_words and len(word) > 2
]

print("\n" + "=" * 60)
print("STOPWORD REMOVAL")
print("=" * 60)

print(filtered_words)

# ============================================================
# Step 5 — N-Gram Model
# ============================================================

N = 2

bigrams = list(ngrams(filtered_words, N))

bigram_strings = [" ".join(bg) for bg in bigrams]

bigram_freq = Counter(bigram_strings)

print("\n" + "=" * 60)
print("TOP BIGRAMS")
print("=" * 60)

for gram, freq in bigram_freq.most_common(10):
    print(f"{gram} --> {freq}")

# ============================================================
# Statistics
# ============================================================

print("\n" + "=" * 60)
print("TEXT STATISTICS")
print("=" * 60)

print(f"Total Sentences : {len(sentences)}")
print(f"Total Words     : {len(words)}")
print(f"Clean Tokens    : {len(filtered_words)}")
print(f"Unique Tokens   : {len(set(filtered_words))}")
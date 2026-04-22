"""
tfidf_vsm.py
TF-IDF + Vector Space Model + Cosine Similarity + Top-K Retrieval
"""

import os, math, heapq
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import preprocess_to_string

def load_corpus(resume_dir="resumes"):
    """Load all resumes. Returns doc_ids list and raw_texts list."""
    files     = sorted(f for f in os.listdir(resume_dir) if f.endswith(".txt"))
    doc_ids   = []
    raw_texts = []
    for fname in files:
        doc_ids.append(fname.replace(".txt",""))
        with open(os.path.join(resume_dir, fname), encoding="utf-8", errors="ignore") as f:
            raw_texts.append(f.read())
    return doc_ids, raw_texts


def build_tfidf_model(raw_texts):
    """
    Preprocess all resumes and build TF-IDF matrix.
    Returns vectorizer and the document-term matrix.
    """
    print("  Building TF-IDF model...")
    clean = [preprocess_to_string(t) for t in raw_texts]

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,   # use 1+log(TF) — dampens high freq terms
        min_df=2,            # ignore terms in fewer than 2 docs
        max_df=0.95,         # ignore terms in more than 95% of docs
        ngram_range=(1, 2),  # use single words AND two-word phrases
    )
    matrix = vectorizer.fit_transform(clean)
    n_docs, n_terms = matrix.shape
    print(f" TF-IDF Matrix: {n_docs} docs × {n_terms} unique terms/bigrams")
    return vectorizer, matrix, clean


def process_query(query_text, vectorizer):
    """
    Preprocess the JD and convert to a TF-IDF vector.
    IMPORTANT: use transform() not fit_transform() — vocabulary is fixed!
    """
    clean_query = preprocess_to_string(query_text)
    return vectorizer.transform([clean_query])


def compute_cosine_similarity(query_vec, tfidf_matrix):
    """
    Cosine Similarity = (A · B) / (|A| × |B|)
    Returns an array of scores — one per document.
    Range: 0 (no match) to 1 (perfect match)
    """
    scores = cosine_similarity(query_vec, tfidf_matrix)
    return scores.flatten()


def top_k_retrieval(doc_ids, scores, k=10):
    """
    Return top-K documents using a min-heap.
    O(n log k) — efficient even for large corpora.
    """
    indexed = list(enumerate(scores))
    top_k   = heapq.nlargest(k, indexed, key=lambda x: x[1])
    return [(doc_ids[i], round(float(s), 4)) for i, s in top_k]


def manual_tfidf_demo():
    """Educational demo: manually compute TF, IDF, TF-IDF on tiny corpus."""
    print("\n" + "=" * 65)
    print("  MANUAL TF-IDF CALCULATION (Educational Demo)")
    print("=" * 65)

    docs = {
        "Resume A": "python machine learning data analysis tensorflow",
        "Resume B": "java spring boot rest api microservices docker",
        "Resume C": "python sql data analysis tableau excel reporting",
    }

    from collections import Counter
    N  = len(docs)
    tokenized = {k: v.split() for k, v in docs.items()}

    key_terms = ["python","data","machine","java","sql"]
    print(f"\n{'Term':<12} {'DF':>4} {'IDF':>7} ", end="")
    for name in docs:
        print(f" | {name.split()[1]:>8} TF   TF-IDF", end="")
    print()
    print("-" * 80)

    for term in key_terms:
        df  = sum(1 for t in tokenized.values() if term in t)
        idf = round(math.log(N / df), 4) if df > 0 else 0
        print(f"{term:<12} {df:>4} {idf:>7} ", end="")
        for tokens in tokenized.values():
            c      = Counter(tokens)
            tf     = round(c[term] / len(tokens), 4)
            tfidf_ = round(tf * idf, 4)
            print(f" | {tf:>12} {tfidf_:>8}", end="")
        print()

    print("\n KEY INSIGHT:")
    print("  'python' in 2/3 docs → lower IDF → less unique to any resume")
    print("  'machine' in 1/3 docs → higher IDF → more distinctive/useful for ranking")


if __name__ == "__main__":
    doc_ids, raw_texts = load_corpus()
    vectorizer, matrix, _ = build_tfidf_model(raw_texts)

    sample_jd = """
    Hiring a Data Scientist with expertise in Python, Machine Learning, TensorFlow,
    SQL, and data analysis. Experience with Pandas, NumPy, Scikit-learn, Tableau,
    and AWS cloud platforms required. NLP or Computer Vision is a plus.
    """

    query_vec = process_query(sample_jd, vectorizer)
    scores    = compute_cosine_similarity(query_vec, matrix)
    top10     = top_k_retrieval(doc_ids, scores, k=10)

    print(f"\n{'Rank':<5} {'Resume':<18} {'Score':>7}  {'Match%':>8}  Bar")
    print("-" * 60)
    for rank, (doc, score) in enumerate(top10, 1):
        bar = "█" * int(score * 60)
        print(f"{rank:<5} {doc:<18} {score:>7.4f}  {score*100:>7.1f}%  {bar}")

    manual_tfidf_demo()
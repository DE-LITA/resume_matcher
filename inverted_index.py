"""
inverted_index.py
Builds an Inverted Index over the resume corpus.
Term → Postings List (set of doc_ids containing that term)
"""

import os
from collections import defaultdict
from preprocessing import preprocess

def build_inverted_index(resume_dir="resumes"):
    """
    Read all .txt resumes → preprocess → build inverted index.

    Returns:
        index     : dict { term → set of doc_ids }
        documents : dict { doc_id → raw text }
    """
    index     = defaultdict(set)
    documents = {}

    files = sorted(f for f in os.listdir(resume_dir) if f.endswith(".txt"))
    print(f" Building Inverted Index from {len(files)} resumes...")

    for fname in files:
        doc_id = fname.replace(".txt", "")
        with open(os.path.join(resume_dir, fname), encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

        documents[doc_id] = raw_text
        tokens = set(preprocess(raw_text))  # unique terms per doc

        for term in tokens:
            index[term].add(doc_id)

    index = dict(index)
    print(f" Index built: {len(index):,} unique terms | {len(documents)} documents")
    return index, documents


def boolean_search(index, query_terms, mode="OR"):
    """
    Boolean search using the inverted index.
    mode="AND" → all terms must be present (strict)
    mode="OR"  → any term can be present (broad)
    """
    if not query_terms:
        return set()

    result = index.get(query_terms[0], set()).copy()
    for term in query_terms[1:]:
        postings = index.get(term, set())
        if mode == "AND":
            result &= postings
        else:
            result |= postings
    return result


if __name__ == "__main__":
    index, documents = build_inverted_index()

    print("\n" + "=" * 65)
    print("  INVERTED INDEX — SAMPLE OUTPUT")
    print("=" * 65)

    show_terms = ["python","machine","docker","sql","tensorflow","react","aws","java"]
    print(f"\n{'Term':<15} {'# Docs':>8}   First 5 Doc IDs")
    print("-" * 65)
    for term in show_terms:
        postings = sorted(index.get(term, set()))
        print(f"{term:<15} {len(postings):>8}   {', '.join(postings[:5])}"
              + (" ..." if len(postings) > 5 else ""))

    print("\n" + "=" * 65)
    print("  BOOLEAN SEARCH DEMO")
    print("=" * 65)
    from preprocessing import preprocess
    query  = "python machine learning"
    terms  = preprocess(query)
    and_r  = boolean_search(index, terms, "AND")
    or_r   = boolean_search(index, terms, "OR")
    print(f"\nQuery: '{query}'  →  Terms after preprocessing: {terms}")
    print(f"AND search result: {len(and_r)} docs  (strict — must have ALL terms)")
    print(f"OR  search result: {len(or_r)} docs  (broad  — must have ANY term)")
    print("\n AND gives high Precision | OR gives high Recall")

    print("\n" + "=" * 65)
    print("  TOP 10 MOST COMMON TERMS IN INDEX")
    print("=" * 65)
    top_terms = sorted(index.items(), key=lambda x: -len(x[1]))[:10]
    for rank, (term, docs) in enumerate(top_terms, 1):
        bar = "█" * (len(docs) // 15)
        print(f"  {rank:>2}. {term:<20} {len(docs):>5} docs  {bar}")
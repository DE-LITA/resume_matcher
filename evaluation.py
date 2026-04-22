"""
evaluation.py
Precision, Recall, F1-Score, Precision@K
"""

def compute_metrics(relevant_docs, retrieved_docs):
    """
    relevant_docs  : set of doc_ids that are truly relevant
    retrieved_docs : list of doc_ids our system returned
    """
    retrieved_set = set(retrieved_docs)
    tp = len(relevant_docs & retrieved_set)   # relevant AND retrieved
    fp = len(retrieved_set - relevant_docs)   # retrieved but NOT relevant
    fn = len(relevant_docs - retrieved_set)   # relevant but NOT retrieved

    precision = tp / len(retrieved_set) if retrieved_set else 0.0
    recall    = tp / len(relevant_docs) if relevant_docs else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision": round(precision, 4),
        "recall"   : round(recall, 4),
        "f1"       : round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "retrieved": len(retrieved_set),
        "relevant" : len(relevant_docs),
    }

def precision_at_k(relevant_docs, retrieved_docs, k):
    """P@K = (relevant in top-K) / K"""
    top_k = retrieved_docs[:k]
    hits  = sum(1 for d in top_k if d in relevant_docs)
    return round(hits / k, 4)


if __name__ == "__main__":
    # Worked example for viva
    relevant  = {"resume_0001","resume_0005","resume_0012","resume_0019",
                 "resume_0023","resume_0047","resume_0088","resume_0103",
                 "resume_0142","resume_0157","resume_0190","resume_0203",
                 "resume_0217","resume_0245","resume_0258","resume_0270",
                 "resume_0281","resume_0292","resume_0297","resume_0300"}

    retrieved = ["resume_0001","resume_0005","resume_0047","resume_0023",
                 "resume_0012","resume_0999","resume_0998","resume_0190",
                 "resume_0997","resume_0157"]

    m = compute_metrics(relevant, retrieved)

    print("=" * 60)
    print("  PRECISION & RECALL — WORKED EXAMPLE")
    print("=" * 60)
    print(f"""
  Corpus size          : 500 resumes
  Relevant resumes     : {m['relevant']}  (ground truth)
  Retrieved (Top-10)   : {m['retrieved']}
  True Positives  (TP) : {m['tp']}   ← relevant AND retrieved 
  False Positives (FP) : {m['fp']}   ← retrieved but wrong 
  False Negatives (FN) : {m['fn']}  ← missed good ones 

  Precision = TP / Retrieved  = {m['tp']}/{m['retrieved']} = {m['precision']}  ({m['precision']*100:.0f}%)
  Recall    = TP / Relevant   = {m['tp']}/{m['relevant']}  = {m['recall']}  ({m['recall']*100:.0f}%)
  F1-Score  = 2×P×R / (P+R)  = {m['f1']}

  Interpretation:
  → Precision {m['precision']*100:.0f}%: Of 10 shown resumes, {m['tp']} were actually relevant.
  → Recall {m['recall']*100:.0f}%: We found {m['tp']} of the {m['relevant']} relevant resumes.
    """)

    for k in [1, 3, 5, 10]:
        pk  = precision_at_k(relevant, retrieved, k)
        bar = "█" * int(pk * 30)
        print(f"  Precision@{k:<3} = {pk:.2f}  {bar}")
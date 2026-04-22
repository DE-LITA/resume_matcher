"""
matcher.py — MAIN PIPELINE
Ties everything together. Run this to see full results.
"""

import os
from inverted_index import build_inverted_index, boolean_search
from tfidf_vsm      import (load_corpus, build_tfidf_model,
                             process_query, compute_cosine_similarity,
                             top_k_retrieval)
from evaluation     import compute_metrics, precision_at_k
from preprocessing  import preprocess

os.makedirs("outputs", exist_ok=True)

# ── Skill extractor (simple keyword matching) ──────────────────────────────────
SKILLS = [
    "python","java","javascript","typescript","r","c++","scala","kotlin","swift",
    "machine learning","deep learning","nlp","computer vision",
    "tensorflow","keras","pytorch","scikit-learn","sklearn","xgboost",
    "pandas","numpy","matplotlib","seaborn","tableau","power bi",
    "sql","mysql","postgresql","mongodb","oracle","redis","firebase","sqlite",
    "aws","azure","gcp","docker","kubernetes","jenkins","terraform","ansible",
    "react","node.js","angular","vue","html","css","bootstrap","django","flask","fastapi",
    "git","linux","bash","rest api","graphql","agile","scrum","jira","excel",
    "apache spark","hadoop","kafka","airflow","etl","data pipeline",
    "android","ios","flutter","react native",
]

def extract_skills(text):
    import re
    text_lower = text.lower()
    found = set()
    for skill in sorted(SKILLS, key=len, reverse=True):
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found.add(skill)
    return found

def compare_skills(jd_text, resume_text):
    jd_skills     = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)
    matched = jd_skills & resume_skills
    missing = jd_skills - resume_skills
    pct     = round(len(matched) / len(jd_skills) * 100, 1) if jd_skills else 0
    return sorted(matched), sorted(missing), pct

def auto_ground_truth(top_results, threshold=0.08):
    return {doc for doc, score in top_results if score >= threshold}

# ── SAMPLE JOB DESCRIPTIONS ───────────────────────────────────────────────────
SAMPLE_JDS = {
    "1": ("Data Scientist",
          "Hiring a Data Scientist with Python, Machine Learning, TensorFlow, SQL, "
          "data analysis, Pandas, NumPy, Scikit-learn, Tableau, and AWS experience."),
    "2": ("DevOps Engineer",
          "Looking for DevOps Engineer skilled in Docker, Kubernetes, Jenkins, AWS, "
          "CI/CD pipelines, Linux, Terraform, Ansible, Prometheus, Bash scripting."),
    "3": ("Full Stack Developer",
          "Need Full Stack Developer with React, Node.js, JavaScript, MongoDB, "
          "REST API, HTML, CSS, Bootstrap, TypeScript, Git, Docker, Agile, Scrum."),
    "4": ("ML Engineer",
          "Hiring ML Engineer with PyTorch, TensorFlow, Python, Scikit-learn, "
          "MLflow, Docker, REST API, NLP, Computer Vision, Apache Spark."),
}

def run_and_display(jd_title, jd_text, doc_ids, raw_texts, index, vectorizer, matrix, k=10):
    jd_skills_found = extract_skills(jd_text)

    # Step 1: Boolean OR pre-filter
    jd_terms   = preprocess(jd_text)
    candidates = boolean_search(index, jd_terms, "OR")

    # Step 2: Query → vector
    query_vec  = process_query(jd_text, vectorizer)

    # Step 3: Cosine similarity
    scores     = compute_cosine_similarity(query_vec, matrix)

    # Step 4: Top-K
    top_k      = top_k_retrieval(doc_ids, scores, k=k)

    # Step 5: Skill matching
    enriched = []
    for doc_id, score in top_k:
        idx     = doc_ids.index(doc_id)
        matched, missing, pct = compare_skills(jd_text, raw_texts[idx])
        enriched.append((doc_id, score, matched, missing, pct))

    # Step 6: Evaluation
    ground_truth = auto_ground_truth(top_k, threshold=0.08)
    retrieved    = [e[0] for e in enriched]
    m = compute_metrics(ground_truth, retrieved)
    p3 = precision_at_k(ground_truth, retrieved, 3)
    p5 = precision_at_k(ground_truth, retrieved, 5)

    # ── Display ────────────────────────────────────────────────────────────────
    output = []
    def w(line=""):
        print(line)
        output.append(line)

    w("=" * 68)
    w(f"  JD ↔ RESUME MATCHER RESULTS")
    w("=" * 68)
    w(f"  JD Title    : {jd_title}")
    w(f"  JD Skills   : {', '.join(sorted(jd_skills_found))}")
    w(f"  Corpus Size : {len(doc_ids)} resumes")
    w(f"  Candidates  : {len(candidates)} (after Boolean OR pre-filter)")
    w()
    w(f"{'Rank':<5} {'Resume':<18} {'Cosine':>7} {'Skill%':>8}  Matched Skills")
    w("-" * 68)
    for rank, (doc_id, score, matched, missing, pct) in enumerate(enriched, 1):
        top_matched = ", ".join(matched[:4]) + ("..." if len(matched) > 4 else "")
        w(f"{rank:<5} {doc_id:<18} {score:>7.4f} {pct:>7.1f}%  {top_matched}")

    w()
    w("-" * 68)
    w("  DETAILED VIEW — TOP 5")
    w("-" * 68)
    for rank, (doc_id, score, matched, missing, pct) in enumerate(enriched[:5], 1):
        w(f"\n  RANK {rank}: {doc_id}")
        w(f"    Cosine Score  : {score:.4f}  ({score*100:.1f}% match)")
        w(f"    Skill Match   : {pct}%")
        w(f"    Matched    : {', '.join(matched) or 'None'}")
        w(f"    Missing    : {', '.join(missing) or 'None'}")

    w()
    w("-" * 68)
    w("  EVALUATION METRICS")
    w("-" * 68)
    w(f"  Precision   = {m['precision']:.4f}  ({m['precision']*100:.1f}%)")
    w(f"  Recall      = {m['recall']:.4f}  ({m['recall']*100:.1f}%)")
    w(f"  F1-Score    = {m['f1']:.4f}")
    w(f"  Precision@3 = {p3:.4f}")
    w(f"  Precision@5 = {p5:.4f}")
    w(f"  TP={m['tp']} | FP={m['fp']} | FN={m['fn']}")
    w("=" * 68)

    with open(f"outputs/results_{jd_title.replace(' ','_')}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(output))
    print(f"\n Saved to outputs/results_{jd_title.replace(' ','_')}.txt")

    return enriched

def main():
    print("=" * 68)
    print("  LOADING CORPUS & BUILDING INDEX + TF-IDF MODEL")
    print("=" * 68)
    doc_ids, raw_texts = load_corpus()
    index, documents   = build_inverted_index()
    vectorizer, matrix, _ = build_tfidf_model(raw_texts)

    print("\n  SELECT JOB DESCRIPTION")
    print("  " + "-" * 30)
    for k, (title, _) in SAMPLE_JDS.items():
        print(f"  [{k}] {title}")
    print("  [5] Enter your own JD")

    choice = input("\n  Enter choice (1-5): ").strip()

    if choice in SAMPLE_JDS:
        jd_title, jd_text = SAMPLE_JDS[choice]
    else:
        jd_title = input("  JD Title: ").strip() or "Custom JD"
        print("  Paste JD (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "": break
            lines.append(line)
        jd_text = " ".join(lines)

    run_and_display(jd_title, jd_text, doc_ids, raw_texts,
                    index, vectorizer, matrix, k=10)

if __name__ == "__main__":
    main()
"""
app.py  —  Streamlit Web UI for the Resume Matcher
----------------------------------------------------
Run:
    python -m streamlit run app.py
"""
 
import os
import sys
import streamlit as st
import pandas as pd
 
sys.path.insert(0, os.path.dirname(__file__))
 
from inverted_index import build_inverted_index, boolean_search
from tfidf_vsm      import (load_corpus, build_tfidf_model,
                             process_query, compute_cosine_similarity,
                             top_k_retrieval)
from evaluation     import compute_metrics, precision_at_k
from matcher        import extract_skills, compare_skills
from preprocessing  import preprocess
 
# ══════════════════════════════════════════════════════════════════════════════
# FIXED auto_ground_truth — relative threshold so metrics always work
# ══════════════════════════════════════════════════════════════════════════════
 
def auto_ground_truth(top_results, relative_cutoff=0.50):
    """
    Mark as RELEVANT if score >= relative_cutoff × best_score.
    Always produces a non-empty ground truth even with low cosine scores.
    """
    if not top_results:
        return set()
    best_score = max(score for _, score in top_results)
    if best_score < 0.01:
        return {doc_id for doc_id, _ in top_results[:3]}
    threshold = best_score * relative_cutoff
    return {doc_id for doc_id, score in top_results if score >= threshold}
 
 
# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
 
st.set_page_config(
    page_title="Resume Matcher — IR Project",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.header {
    background: linear-gradient(135deg,#0f3460,#16213e);
    color: white; padding: 2rem 2.5rem;
    border-radius: 16px; margin-bottom: 1.5rem;
}
.header h1 { font-size: 1.9rem; margin: 0 0 0.3rem; }
.header p  { opacity: .75; font-size: .9rem; margin: 0; }
.card {
    background: white; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 1.2rem 1.5rem;
    margin-bottom: .9rem; border-left: 5px solid #0f3460;
    box-shadow: 0 2px 8px rgba(0,0,0,.06);
}
.badge {
    display: inline-block; padding: 3px 10px;
    border-radius: 99px; font-size: .75rem;
    font-weight: 600; margin: 2px;
}
.matched { background:#d1fae5; color:#065f46; }
.missing { background:#fee2e2; color:#991b1b; }
.mcard {
    background: white; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 1rem;
    text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,.05);
}
.mval { font-size: 1.8rem; font-weight: 700; color: #0f3460; }
.mlbl {
    font-size: .72rem; color: #64748b; margin-top: .3rem;
    text-transform: uppercase; letter-spacing: .05em;
}
</style>
""", unsafe_allow_html=True)
 
# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
 
with st.sidebar:
    st.markdown("### Settings")
    top_k    = st.slider("Top-K Results",  3, 20, 10)
    detail_n = st.slider("Cards to show",  1, 10,  5)
    rel_cutoff = st.slider(
        "Relevance cutoff (% of top score)",
        min_value=10, max_value=90, value=50, step=5,
        help="Resume is RELEVANT if its score >= this % of the best score."
    )
    st.markdown("---")
    st.markdown("### Sample JDs")
    sample = st.selectbox("Load sample:", [
        "-- pick one --", "Data Scientist", "DevOps Engineer",
        "Full Stack Developer", "ML Engineer",
    ])
    SAMPLES = {
        "Data Scientist":
            "Hiring Data Scientist with Python, Machine Learning, TensorFlow, SQL, "
            "Pandas, NumPy, Scikit-learn, Tableau, AWS, NLP, Computer Vision.",
        "DevOps Engineer":
            "DevOps Engineer: Docker, Kubernetes, Jenkins, AWS, CI/CD, Linux, "
            "Terraform, Ansible, Prometheus, Grafana, Bash.",
        "Full Stack Developer":
            "Full Stack Developer: React, Node.js, JavaScript, MongoDB, REST API, "
            "HTML, CSS, Bootstrap, TypeScript, Git, Docker, Agile.",
        "ML Engineer":
            "ML Engineer: PyTorch, TensorFlow, Python, Scikit-learn, MLflow, "
            "Docker, REST API, NLP, Computer Vision, Apache Spark.",
    }
    st.markdown("---")
    st.markdown("""
**IR Concepts Used:**
- Inverted Index
- TF-IDF
- Vector Space Model
- Cosine Similarity
- Top-K Retrieval
- Precision & Recall
""")
 
# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
 
st.markdown("""
<div class="header">
  <h1>Job Description &lt;-&gt; Resume Matcher</h1>
  <p>Information Retrieval Project &nbsp;|&nbsp;
     TF-IDF &nbsp;|&nbsp; Vector Space Model &nbsp;|&nbsp;
     Cosine Similarity &nbsp;|&nbsp; Inverted Index</p>
</div>
""", unsafe_allow_html=True)
 
# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
 
RESUME_DIR = "resumes"
 
@st.cache_resource(show_spinner="Loading and indexing resumes...")
def load_all():
    doc_ids, raw_texts        = load_corpus(RESUME_DIR)
    index, documents          = build_inverted_index(RESUME_DIR)
    vectorizer, matrix, clean = build_tfidf_model(raw_texts)
    return doc_ids, raw_texts, index, documents, vectorizer, matrix
 
if not os.path.exists(RESUME_DIR) or not os.listdir(RESUME_DIR):
    st.error("No resumes found! Run `python generate_resumes.py` first.")
    st.stop()
 
doc_ids, raw_texts, index, documents, vectorizer, matrix = load_all()
 
# ── Stats row ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
for col, val, lbl in [
    (c1, len(doc_ids),                "Total Resumes"),
    (c2, len(vectorizer.vocabulary_), "Unique Terms"),
    (c3, top_k,                       "Top-K"),
    (c4, "TF-IDF",                    "Ranking Model"),
]:
    col.markdown(
        f'<div class="mcard"><div class="mval">{val}</div>'
        f'<div class="mlbl">{lbl}</div></div>',
        unsafe_allow_html=True,
    )
 
st.markdown("<br>", unsafe_allow_html=True)
 
# ══════════════════════════════════════════════════════════════════════════════
# JD INPUT
# ══════════════════════════════════════════════════════════════════════════════
 
st.markdown("### Enter Job Description")
default_jd = SAMPLES.get(sample, "")
jd_text = st.text_area(
    "Paste Job Description here:",
    value=default_jd,
    height=160,
    placeholder="e.g. Looking for a Python developer with Machine Learning and SQL...",
)
 
# Single button — prevents DuplicateElementId error
run_clicked = st.button("Match Resumes", type="primary", key="match_btn")
 
# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE + RESULTS
# ══════════════════════════════════════════════════════════════════════════════
 
if run_clicked and jd_text.strip():
 
    with st.spinner("Running IR pipeline..."):
 
        # 1. Extract skills from JD
        jd_skills  = extract_skills(jd_text)
 
        # 2. Boolean OR pre-filter using inverted index
        jd_terms   = preprocess(jd_text)
        candidates = boolean_search(index, jd_terms, "OR")
 
        # 3. Convert JD to TF-IDF vector
        query_vec  = process_query(jd_text, vectorizer)
 
        # 4. Cosine similarity vs all resumes
        scores     = compute_cosine_similarity(query_vec, matrix)
 
        # 5. Top-K retrieval using min-heap
        top_k_res  = top_k_retrieval(doc_ids, scores, k=top_k)
 
        # 6. Skill comparison per resume
        enriched = []
        for doc_id, score in top_k_res:
            idx = doc_ids.index(doc_id)
            matched, missing, pct = compare_skills(jd_text, raw_texts[idx])
            enriched.append({
                "doc_id" : doc_id,
                "score"  : score,
                "matched": matched,
                "missing": missing,
                "pct"    : pct,
                "raw"    : raw_texts[idx],
            })
 
        # 7. Evaluation — relative threshold (FIXED)
        gt   = auto_ground_truth(top_k_res, relative_cutoff=rel_cutoff / 100)
        retr = [e["doc_id"] for e in enriched]
        m    = compute_metrics(gt, retr)
        p3   = precision_at_k(gt, retr, 3)
        p5   = precision_at_k(gt, retr, 5)
 
        best_score  = top_k_res[0][1] if top_k_res else 0
        rel_thresh  = best_score * (rel_cutoff / 100)
 
    # ── Skills detected ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"### JD Skills Detected ({len(jd_skills)})")
    if jd_skills:
        st.markdown(
            " ".join(
                f'<span class="badge matched">&#10003; {s}</span>'
                for s in sorted(jd_skills)
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info("No known skills detected. Add specific tech terms to the JD.")
 
    # ── Summary cards ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Results Summary")
    best = enriched[0] if enriched else {}
    m1, m2, m3, m4, m5 = st.columns(5)
    for col, val, lbl in [
        (m1, f"{best.get('score', 0)*100:.1f}%", "Top Score"),
        (m2, f"{best.get('pct',   0)}%",          "Top Skill Match"),
        (m3, f"{m['precision']*100:.1f}%",         "Precision"),
        (m4, f"{m['recall']*100:.1f}%",            "Recall"),
        (m5, f"{m['f1']:.3f}",                     "F1-Score"),
    ]:
        col.markdown(
            f'<div class="mcard"><div class="mval">{val}</div>'
            f'<div class="mlbl">{lbl}</div></div>',
            unsafe_allow_html=True,
        )
 
    # ── Ranked results ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"### Top-{top_k} Matched Resumes")
    tab1, tab2 = st.tabs(["Cards View", "Table View"])
 
    with tab1:
        colors = ["#e94560", "#f59e0b", "#10b981", "#3b82f6", "#8b5cf6"]
        for rank, r in enumerate(enriched[:detail_n], 1):
            color = colors[rank - 1] if rank <= 5 else "#94a3b8"
            bar_w = min(int(r["score"] * 400), 100)
            matched_html = " ".join(
                f'<span class="badge matched">&#10003; {s}</span>'
                for s in r["matched"]
            )
            missing_html = " ".join(
                f'<span class="badge missing">&#10007; {s}</span>'
                for s in r["missing"]
            )
            snippet     = r["raw"][:220].replace("\n", " ").strip()
            is_relevant = r["doc_id"] in gt
            rel_tag = (
                '<span style="background:#d1fae5;color:#065f46;padding:2px 8px;'
                'border-radius:99px;font-size:.72rem;font-weight:600;">'
                ' RELEVANT</span>'
                if is_relevant else
                '<span style="background:#f1f5f9;color:#64748b;padding:2px 8px;'
                'border-radius:99px;font-size:.72rem;">not relevant</span>'
            )
            st.markdown(f"""
<div class="card" style="border-left-color:{color}">
  <strong style="font-size:1.05rem">#{rank} &nbsp; {r['doc_id']}</strong>
  &nbsp;&nbsp;{rel_tag}
  <span style="float:right; color:#64748b; font-size:.88rem">
    Cosine: <b>{r['score']:.4f}</b> &nbsp;|&nbsp;
    Skill Match: <b>{r['pct']}%</b>
  </span>
  <div style="background:#f1f5f9; border-radius:99px; height:8px;
              margin:.7rem 0; overflow:hidden;">
    <div style="width:{bar_w}%; height:8px; border-radius:99px;
                background:linear-gradient(90deg,{color},#0f3460);"></div>
  </div>
  <div style="margin-bottom:.4rem;">
    {matched_html if matched_html
      else "<em style='color:#94a3b8'>No matched skills found</em>"}
  </div>
  <div>{missing_html}</div>
  <div style="margin-top:.7rem; font-size:.8rem; color:#64748b;">
    {snippet}...
  </div>
</div>
""", unsafe_allow_html=True)
 
    with tab2:
        rows = [
            {
                "Rank"        : i + 1,
                "Resume"      : r["doc_id"],
                "Cosine Score": f"{r['score']:.4f}",
                "Skill Match" : f"{r['pct']}%",
                "Relevant?"   : "YES" if r["doc_id"] in gt else "no",
                "Matched"     : ", ".join(r["matched"][:5]),
                "Missing"     : ", ".join(r["missing"][:5]),
            }
            for i, r in enumerate(enriched)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
 
    # ── Evaluation ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Evaluation Metrics")
 
    st.caption(
        f"Ground truth: resumes with cosine score >= {rel_thresh:.4f} "
        f"({rel_cutoff}% of best score {best_score:.4f}) "
        f"are marked RELEVANT. Total relevant = {m['relevant']}"
    )
 
    ec1, ec2 = st.columns([3, 2])
 
    with ec1:
        eval_df = pd.DataFrame({
            "Metric" : [
                "Precision", "Recall", "F1-Score",
                "Precision@3", "Precision@5"
            ],
            "Value"  : [
                m["precision"], m["recall"], m["f1"], p3, p5
            ],
            "As %"   : [
                f"{v*100:.1f}%"
                for v in [m["precision"], m["recall"], m["f1"], p3, p5]
            ],
            "Meaning": [
                "Of retrieved resumes, how many are relevant",
                "Of all relevant resumes, how many were found",
                "Balance of Precision and Recall",
                "Precision using only top-3 results",
                "Precision using only top-5 results",
            ]
        })
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
 
    # ── Confusion matrix — using native Streamlit (no custom HTML) ────────────
    with ec2:
        st.markdown("**Confusion Matrix**")
        r1, r2, r3 = st.columns(3)
        r1.metric(
            label=" TP",
            value=m['tp'],
            help="True Positive: Relevant AND Retrieved"
        )
        r2.metric(
            label=" FP",
            value=m['fp'],
            help="False Positive: Retrieved but NOT Relevant"
        )
        r3.metric(
            label=" FN",
            value=m['fn'],
            help="False Negative: Relevant but NOT Retrieved"
        )
        st.markdown("""
**Formulas:**
```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 x P x R / (P + R)
```
""")
 
    # ── IR Quick Reference ────────────────────────────────────────────────────
    with st.expander("IR Concepts — Quick Reference"):
        st.markdown("""
| Concept | Formula | Meaning |
|---|---|---|
| **TF** | count(t,d) / len(d) | How often term appears in doc |
| **IDF** | log(N / df(t)) | How rare the term is across corpus |
| **TF-IDF** | TF x IDF | Final importance weight of term |
| **Cosine Sim** | A.B / (|A|x|B|) | Similarity score 0 to 1 |
| **Precision** | TP / (TP+FP) | How accurate are results |
| **Recall** | TP / (TP+FN) | How many good docs were found |
| **F1** | 2xPxR / (P+R) | Harmonic mean of P and R |
| **P@K** | Relevant in top-K / K | Precision at rank K |
""")
 
elif run_clicked and not jd_text.strip():
    st.warning("Please enter a Job Description before clicking Match Resumes.")
 
else:
    st.info("Enter a Job Description above and click Match Resumes to start.")
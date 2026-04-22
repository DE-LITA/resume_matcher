"""
skill_matcher.py
----------------
Extracts and compares skills between a Job Description and a Resume.

Features:
  1. Skill extraction  — find known tech skills in text
  2. Matched skills    — skills common to JD and resume
  3. Missing skills    — skills in JD but not in resume
  4. Match percentage  — fraction of JD skills found in resume
  5. Simple spell correction — fuzzy matching for typos
"""

import re
from difflib import get_close_matches

# ══════════════════════════════════════════════════════════════════════════════
# MASTER SKILLS DICTIONARY
# (grouped by category — easy to extend)
# ══════════════════════════════════════════════════════════════════════════════

SKILLS_DB = {
    "Programming Languages": [
        "python","java","c++","c","javascript","typescript","r","scala",
        "go","ruby","php","swift","kotlin","matlab","bash","perl","rust",
    ],
    "Data Science & ML": [
        "machine learning","deep learning","nlp","natural language processing",
        "computer vision","scikit-learn","sklearn","tensorflow","keras",
        "pytorch","xgboost","lightgbm","pandas","numpy","scipy","matplotlib",
        "seaborn","plotly","statistics","data analysis","feature engineering",
        "model deployment","mlops","mlflow","feature selection","regression",
        "classification","clustering","neural network","random forest",
        "gradient boosting","time series","forecasting","recommendation system",
    ],
    "Databases": [
        "sql","mysql","postgresql","sqlite","oracle","mongodb","redis",
        "cassandra","dynamodb","elasticsearch","neo4j","hbase","firebase",
        "nosql","database","db","query","stored procedure","indexing",
    ],
    "Cloud & DevOps": [
        "aws","azure","gcp","google cloud","docker","kubernetes","jenkins",
        "terraform","ansible","ci/cd","devops","linux","bash","shell",
        "git","github","gitlab","bitbucket","prometheus","grafana","helm",
        "cloudformation","s3","lambda","ec2","rds","iam","vpc",
    ],
    "Web Development": [
        "html","css","javascript","react","angular","vue","node.js","nodejs",
        "express","django","flask","fastapi","rest api","graphql","bootstrap",
        "tailwind","next.js","spring","spring boot","asp.net","laravel",
        "jquery","webpack","redux","typescript",
    ],
    "Data Engineering": [
        "spark","apache spark","hadoop","kafka","airflow","hive","pig",
        "etl","data pipeline","data warehouse","snowflake","bigquery",
        "redshift","dbt","databricks","pyspark","flink",
    ],
    "Mobile": [
        "android","ios","flutter","react native","kotlin","swift","xamarin",
        "firebase","mobile development","xcode","android studio",
    ],
    "Tools & Methodologies": [
        "agile","scrum","jira","confluence","tableau","power bi","excel",
        "powerpoint","git","github","bitbucket","ci/cd","tdd","bdd",
        "rest","soap","microservices","design patterns","oop",
        "data structures","algorithms",
    ],
    "Security": [
        "cybersecurity","penetration testing","ethical hacking","firewalls",
        "siem","cryptography","wireshark","owasp","network security","vpn",
        "ssl","tls","vulnerability assessment","ceh","cissp",
    ],
}

# Flat list of all skills (for fast lookup)
ALL_SKILLS = sorted(
    {skill for skills in SKILLS_DB.values() for skill in skills},
    key=len, reverse=True   # longest first → match "machine learning" before "machine"
)

# ══════════════════════════════════════════════════════════════════════════════
# SKILL EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_skills(text: str) -> set[str]:
    """
    Scan text for known skills (case-insensitive, whole-word match).

    Strategy:
      1. Try to match multi-word skills first (e.g. "machine learning")
      2. Then single-word skills

    Returns:
        set of found skill strings (lowercase)
    """
    text_lower = text.lower()
    found = set()

    for skill in ALL_SKILLS:
        # Use word-boundary regex for clean matching
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.add(skill)

    return found


# ══════════════════════════════════════════════════════════════════════════════
# SPELL CORRECTION  (fuzzy match for typos)
# ══════════════════════════════════════════════════════════════════════════════

def spell_correct_skills(text: str, cutoff: float = 0.85) -> str:
    """
    Simple spell correction: for each word in text, if it's close to a known
    skill, replace it with the canonical skill name.

    Args:
        text   : raw input string
        cutoff : similarity threshold (0–1); higher = stricter matching

    Example:
        "pytho, machne learning, tensorfow"
        → "python, machine learning, tensorflow"
    """
    words  = text.split()
    result = []
    for word in words:
        w = word.lower().strip(".,;:()")
        matches = get_close_matches(w, ALL_SKILLS, n=1, cutoff=cutoff)
        if matches and len(w) > 3:       # avoid correcting very short words
            result.append(matches[0])
        else:
            result.append(word)
    return " ".join(result)


# ══════════════════════════════════════════════════════════════════════════════
# SKILL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def compare_skills(jd_text: str, resume_text: str) -> dict:
    """
    Compare skills between Job Description and a resume.

    Returns a dict with:
        jd_skills      : all skills found in JD
        resume_skills  : all skills found in resume
        matched        : skills in both JD and resume  
        missing        : skills in JD but NOT in resume  
        extra          : skills in resume but NOT in JD  
        match_score    : matched / jd_skills  (0–1)
        match_pct      : match_score × 100
    """
    jd_skills     = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)

    matched = jd_skills & resume_skills
    missing = jd_skills - resume_skills
    extra   = resume_skills - jd_skills

    match_score = len(matched) / len(jd_skills) if jd_skills else 0.0

    return {
        "jd_skills"    : sorted(jd_skills),
        "resume_skills": sorted(resume_skills),
        "matched"      : sorted(matched),
        "missing"      : sorted(missing),
        "extra"        : sorted(extra),
        "match_score"  : round(match_score, 4),
        "match_pct"    : round(match_score * 100, 1),
    }


def skill_category(skill: str) -> str:
    """Return the category of a skill."""
    for cat, skills in SKILLS_DB.items():
        if skill in skills:
            return cat
    return "Other"


# ══════════════════════════════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    jd = """
    We are looking for a Data Scientist with strong experience in Python,
    Machine Learning, TensorFlow, SQL, and AWS. The role requires expertise
    in data analysis, Pandas, NumPy, Scikit-learn, and Tableau.
    Knowledge of Docker and Git is a bonus.
    """

    resume = """
    TECHNICAL SKILLS: Python, SQL, Pandas, NumPy, Scikit-learn, Matplotlib,
    TensorFlow, Git, Linux, Excel, Jupyter.
    PROJECTS: Built a machine learning model for price prediction using Python
    and Scikit-learn. Deployed it on a Flask REST API.
    """

    # Test spell correction
    typo_text = "Seeking a pytho developer with machin lerning and tensorflo skills"
    corrected  = spell_correct_skills(typo_text)

    print("=" * 65)
    print("  SPELL CORRECTION DEMO")
    print("=" * 65)
    print(f"Original : {typo_text}")
    print(f"Corrected: {corrected}")

    # Compare skills
    result = compare_skills(jd, resume)

    print("\n" + "=" * 65)
    print("  SKILL MATCHING REPORT")
    print("=" * 65)
    print(f"\n JD Skills    ({len(result['jd_skills'])}): {', '.join(result['jd_skills'])}")
    print(f" Resume Skills({len(result['resume_skills'])}): {', '.join(result['resume_skills'])}")

    print(f"\n MATCHED ({len(result['matched'])}): {', '.join(result['matched'])}")
    print(f" MISSING ({len(result['missing'])}): {', '.join(result['missing'])}")
    print(f" EXTRA   ({len(result['extra'])}): {', '.join(result['extra'])}")

    print(f"\n SKILL MATCH SCORE: {result['match_pct']}%")

    print("\n" + "─" * 65)
    print("  SKILLS BY CATEGORY")
    print("─" * 65)
    for skill in result["matched"]:
        cat = skill_category(skill)
        print(f"    {skill:<25} [{cat}]")

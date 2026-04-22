"""
generate_resumes.py
Converts Kaggle Resume.csv into individual .txt files
Run this FIRST before anything else.
"""

import pandas as pd
import os

# ── Create output folder ───────────────────────────────────────────────────────
os.makedirs("resumes", exist_ok=True)

# ── Check if Kaggle CSV exists, otherwise use synthetic data ──────────────────
if os.path.exists("Resume.csv"):
    print(" Found Resume.csv — using real Kaggle dataset...")
    df = pd.read_csv("Resume.csv")

    # The Kaggle dataset has columns: ID, Resume_str, Resume_html, Category
    count = 0
    for _, row in df.iterrows():
        doc_id   = f"resume_{count+1:04d}"
        filename = f"resumes/{doc_id}.txt"
        content  = f"Category: {row['Category']}\n\n{row['Resume_str']}"
        with open(filename, "w", encoding="utf-8", errors="ignore") as f:
            f.write(content)
        count += 1
        if count >= 500:   # take 500 as professor asked
            break

    print(f" Saved {count} resumes from Kaggle dataset to resumes/ folder.")

else:
    # ── Fallback: Generate synthetic resumes ──────────────────────────────────
    print(" Resume.csv not found — generating synthetic resumes...")
    import random

    NAMES = ["Aarav Sharma","Priya Patel","Rohit Verma","Sneha Iyer",
             "Kiran Mehta","Divya Nair","Arjun Rao","Neha Gupta",
             "Vikram Singh","Pooja Joshi","Rahul Kumar","Anjali Das"]

    DOMAINS = ["Data Science","Software Engineering","Web Development",
               "Machine Learning","DevOps","Cybersecurity","Cloud Computing",
               "Business Analysis","Database Administration","Mobile Development"]

    SKILLS = {
        "Data Science":        ["Python","Pandas","NumPy","Scikit-learn","TensorFlow","SQL","Tableau","Statistics","Matplotlib","R"],
        "Software Engineering":["Java","C++","Python","Git","REST API","Spring Boot","Microservices","Docker","Linux","SQL"],
        "Web Development":     ["HTML","CSS","JavaScript","React","Node.js","MongoDB","Express","Bootstrap","Git","TypeScript"],
        "Machine Learning":    ["Python","TensorFlow","PyTorch","Scikit-learn","Keras","NLP","Computer Vision","SQL","Pandas","MLflow"],
        "DevOps":              ["Docker","Kubernetes","Jenkins","AWS","Terraform","Linux","Git","CI/CD","Ansible","Bash"],
        "Cybersecurity":       ["Network Security","Penetration Testing","Firewalls","SIEM","Python","Linux","Cryptography","Wireshark"],
        "Cloud Computing":     ["AWS","Azure","GCP","Docker","Kubernetes","Terraform","S3","Lambda","Linux","Python"],
        "Business Analysis":   ["Excel","SQL","Tableau","Power BI","JIRA","Agile","Scrum","Requirements Gathering","Data Analysis"],
        "Database Administration":["SQL","MySQL","PostgreSQL","Oracle","MongoDB","Redis","Backup Recovery","Performance Tuning","Python"],
        "Mobile Development":  ["Android","iOS","React Native","Flutter","Kotlin","Swift","Java","Firebase","REST API","Git"],
    }

    UNIVERSITIES = ["IIT Bombay","NIT Surathkal","BITS Pilani","VTU","Anna University",
                    "Manipal Institute","SRM University","Amity University"]

    COMPANIES = ["Infosys","TCS","Wipro","HCL","Tech Mahindra","Accenture","IBM","Cognizant"]

    PROJECTS = [
        "Built a sentiment analysis tool using Python and NLTK on Twitter data",
        "Developed a REST API for an e-commerce platform using Node.js and MongoDB",
        "Created a real-time chat application using WebSockets and React",
        "Designed a machine learning model to predict house prices using Scikit-learn",
        "Implemented an image classification system using TensorFlow and CNN",
        "Built a student management system with MySQL and Java Spring Boot",
        "Developed a weather forecasting dashboard using Python and Tableau",
        "Created a recommendation system using collaborative filtering in Python",
        "Built a CI/CD pipeline using Jenkins and Docker for microservices",
        "Implemented a plagiarism detection tool using TF-IDF and Cosine Similarity",
        "Developed a mobile expense tracker app using Flutter and Firebase",
        "Built an inventory management system with PostgreSQL and Django",
    ]

    for i in range(1, 501):
        name    = random.choice(NAMES)
        domain  = random.choice(DOMAINS)
        skills  = random.sample(SKILLS[domain], k=random.randint(5, 8))
        univ    = random.choice(UNIVERSITIES)
        exp     = random.randint(0, 6)
        company = random.choice(COMPANIES) if exp > 0 else None
        projs   = random.sample(PROJECTS, k=random.randint(2, 3))
        cgpa    = round(random.uniform(6.5, 9.8), 1)

        lines = [
            f"Name: {name}",
            f"Email: {name.split()[0].lower()}{i}@gmail.com",
            "",
            "OBJECTIVE",
            f"Seeking a position in {domain} to apply skills in {', '.join(skills[:3])}.",
            "",
            "EDUCATION",
            f"B.Tech in Computer Science | {univ} | CGPA: {cgpa}/10",
            "",
            "TECHNICAL SKILLS",
            ", ".join(skills),
            "",
            "WORK EXPERIENCE",
        ]
        if company:
            lines += [f"{domain} role at {company} | {exp} years",
                      f"  - Worked with {skills[0]} and {skills[1]}",
                      f"  - Delivered features using Agile methodology"]
        else:
            lines.append("Fresher | Internship completed")

        lines += ["", "PROJECTS"]
        for j, p in enumerate(projs, 1):
            lines.append(f"  {j}. {p}")

        content = "\n".join(lines)
        with open(f"resumes/resume_{i:04d}.txt", "w", encoding="utf-8") as f:
            f.write(content)

    print(" Generated 500 synthetic resumes in resumes/ folder.")
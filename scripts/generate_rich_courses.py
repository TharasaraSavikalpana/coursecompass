import pandas as pd
import numpy as np
import random
from pathlib import Path

def generate_rich_metadata():
    print("Loading courses.csv...")
    file_path = Path("data/raw/courses.csv")
    if not file_path.exists():
        print("Error: data/raw/courses.csv not found.")
        return

    df = pd.read_csv(file_path)
    
    # Define generation heuristic databases
    skills_db = {
        'Data Science': ['Python', 'SQL', 'Data Analytics', 'Pandas', 'Machine Learning', 'Statistics', 'R', 'Data Viz'],
        'Web Development': ['HTML', 'CSS', 'JavaScript', 'React', 'Node.js', 'Frontend', 'Backend', 'Full Stack', 'Web APIs'],
        'Machine Learning': ['Python', 'TensorFlow', 'PyTorch', 'Deep Learning', 'Neural Networks', 'Math', 'Algorithms'],
        'Cloud Computing': ['AWS', 'Azure', 'GCP', 'DevOps', 'Docker', 'Kubernetes', 'Cloud Architecture'],
        'Cybersecurity': ['Network Security', 'Ethical Hacking', 'Cryptography', 'Risk Management', 'Security Policies'],
        'Business Analytics': ['Excel', 'Tableau', 'Power BI', 'Business Strategy', 'Financial Analysis', 'SQL'],
        'UI/UX Design': ['Figma', 'User Research', 'Prototyping', 'Wireframing', 'Design Thinking', 'Adobe XD'],
        'Mobile Development': ['Swift', 'Kotlin', 'React Native', 'Flutter', 'iOS', 'Android', 'Mobile UI']
    }

    def generate_skills(subject, level):
        pool = skills_db.get(subject, ['General Skill', 'Problem Solving', 'Communication'])
        # Pick 3 to 6 skills
        k = random.randint(3, 6)
        chosen = random.sample(pool, min(k, len(pool)))
        return ", ".join(chosen)

    def generate_prereqs(level):
        if level == "Beginner":
            return "None"
        elif level == "Intermediate":
            return random.choice(["Basic programming experience", "Introductory knowledge of the subject", "Familiarity with basic tools"])
        else:
            return random.choice(["Strong foundation in the subject", "2+ years experience", "Advanced mathematics", "Prior intermediate courses"])

    def generate_description(row):
        return f"This {row['level'].lower()} level course on {row['subject']} offers comprehensive training on key topics including {row['skills_covered']}. Designed for learners who want to master {row['subject']} via {row['platform']}. With {row['duration_hours']} hours of content, you will gain practical, hands-on experience."

    print("Generating new metadata columns...")
    
    # Apply synthetic generation
    np.random.seed(42)
    random.seed(42)

    df['skills_covered'] = df.apply(lambda row: generate_skills(row.get('subject', ''), row.get('level', '')), axis=1)
    df['prerequisites'] = df['level'].apply(generate_prereqs)
    
    # Generate instructor quality (correlated slightly with rating)
    df['instructor_quality'] = df['rating'].apply(lambda r: round(min(5.0, r + np.random.normal(0, 0.2)), 1))
    
    # Generate certifications
    df['certification_type'] = np.random.choice(
        ["Professional Certificate", "Course Certificate", "Micro-credential", "Specialization"], 
        size=len(df),
        p=[0.3, 0.5, 0.1, 0.1]
    )
    
    # Generate enrollment counts
    df['enrollment_count'] = df['rating'].apply(lambda r: int(max(100, np.random.exponential(5000) * (r/5.0))))
    
    # Format
    df['format'] = np.random.choice(
        ["Video + Interactive", "Video + Assignments", "Text + Interactive", "Mixed Media"],
        size=len(df),
        p=[0.4, 0.4, 0.1, 0.1]
    )
    
    # Description
    df['description'] = df.apply(generate_description, axis=1)

    print("Saving back to data/raw/courses.csv...")
    df.to_csv(file_path, index=False)
    print("Enhanced course metadata successfully generated and saved!")

if __name__ == "__main__":
    generate_rich_metadata()

"""
CourseCompass — Research-Grade Dataset Generator v2.0
Generates 20,000+ courses, 10,000 learners, 100,000+ interactions
with rich features: skills, prerequisites, certification, enrollment counts,
instructor, review counts, and realistic temporal patterns.
"""

import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

try:
    from courses_data import get_courses
except ImportError:
    def get_courses():
        return []


DATA_DIR = os.path.join("data", "raw")
COURSES_PATH = os.path.join(DATA_DIR, "courses.csv")
LEARNERS_PATH = os.path.join(DATA_DIR, "learners.csv")
INTERACTIONS_PATH = os.path.join(DATA_DIR, "interactions.csv")


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════
# COURSE GENERATION — 20,000 courses across 12 platforms
# ══════════════════════════════════════════════════════════

SUBJECTS = [
    "Data Science", "Machine Learning", "Web Development",
    "Mobile Development", "Cloud Computing", "Cybersecurity",
    "Business", "Finance", "Design", "Personal Development",
]

LEVELS = ["Beginner", "Intermediate", "Advanced"]
LANGUAGES = ["English", "Spanish", "French", "German", "Hindi", "Chinese", "Japanese", "Sinhala", "Tamil"]

PLATFORMS_INFO = [
    {"name": "Coursera", "base_url": "https://www.coursera.org/learn/", "free_prob": 0.65, "trust": 0.90},
    {"name": "Udemy", "base_url": "https://www.udemy.com/course/", "free_prob": 0.0, "trust": 0.78},
    {"name": "edX", "base_url": "https://www.edx.org/course/", "free_prob": 0.60, "trust": 0.88},
    {"name": "LinkedIn Learning", "base_url": "https://www.linkedin.com/learning/", "free_prob": 0.0, "trust": 0.85},
    {"name": "Pluralsight", "base_url": "https://www.pluralsight.com/courses/", "free_prob": 0.0, "trust": 0.82},
    {"name": "Khan Academy", "base_url": "https://www.khanacademy.org/", "free_prob": 1.0, "trust": 0.88},
    {"name": "Codecademy", "base_url": "https://www.codecademy.com/learn/", "free_prob": 0.3, "trust": 0.80},
    {"name": "FutureLearn", "base_url": "https://www.futurelearn.com/courses/", "free_prob": 0.5, "trust": 0.78},
    {"name": "Udacity", "base_url": "https://www.udacity.com/course/", "free_prob": 0.0, "trust": 0.84},
    {"name": "FreeCodeCamp", "base_url": "https://www.freecodecamp.org/learn/", "free_prob": 1.0, "trust": 0.82},
    {"name": "Skillshare", "base_url": "https://www.skillshare.com/classes/", "free_prob": 0.0, "trust": 0.72},
    {"name": "Alison", "base_url": "https://alison.com/course/", "free_prob": 1.0, "trust": 0.70},
]

# Skills by subject — used for skills_covered + prerequisites
SUBJECT_SKILLS = {
    "Data Science": {
        "core": ["Python", "R", "SQL", "Statistics", "Data Visualization", "Pandas", "NumPy",
                 "Data Cleaning", "Exploratory Data Analysis", "Data Wrangling"],
        "advanced": ["Big Data", "Spark", "Hadoop", "Tableau", "Power BI", "A/B Testing",
                     "Bayesian Statistics", "Time Series Analysis", "ETL Pipelines"],
    },
    "Machine Learning": {
        "core": ["Python", "Scikit-Learn", "Linear Algebra", "Calculus", "Probability",
                 "Supervised Learning", "Unsupervised Learning", "Feature Engineering"],
        "advanced": ["Deep Learning", "TensorFlow", "PyTorch", "NLP", "Computer Vision",
                     "Reinforcement Learning", "GANs", "Transformers", "MLOps", "Model Deployment"],
    },
    "Web Development": {
        "core": ["HTML", "CSS", "JavaScript", "Git", "Responsive Design", "DOM Manipulation"],
        "advanced": ["React", "Angular", "Vue.js", "Node.js", "Express", "TypeScript",
                     "REST APIs", "GraphQL", "MongoDB", "PostgreSQL", "Docker", "CI/CD"],
    },
    "Mobile Development": {
        "core": ["Java", "Kotlin", "Swift", "XML", "JSON", "Mobile UI Design"],
        "advanced": ["React Native", "Flutter", "Dart", "iOS SDK", "Android SDK",
                     "Firebase", "App Store Deployment", "Push Notifications", "State Management"],
    },
    "Cloud Computing": {
        "core": ["Linux", "Networking Basics", "Virtualization", "Cloud Concepts", "IAM"],
        "advanced": ["AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
                     "Serverless", "Microservices", "Cloud Security", "CI/CD Pipelines"],
    },
    "Cybersecurity": {
        "core": ["Networking", "Linux", "Operating Systems", "Cryptography", "Security Fundamentals"],
        "advanced": ["Penetration Testing", "SIEM", "Incident Response", "Malware Analysis",
                     "Ethical Hacking", "Vulnerability Assessment", "SOC Operations", "Forensics"],
    },
    "Business": {
        "core": ["Business Strategy", "Marketing", "Project Management", "Communication", "Analytics"],
        "advanced": ["Digital Marketing", "SEO", "Data-Driven Decision Making", "Agile",
                     "Leadership", "Negotiation", "Supply Chain", "Entrepreneurship"],
    },
    "Finance": {
        "core": ["Accounting", "Financial Statements", "Excel", "Economics", "Investment Basics"],
        "advanced": ["Financial Modeling", "Risk Management", "Portfolio Theory", "Derivatives",
                     "Cryptocurrency", "Blockchain", "Algorithmic Trading", "Valuation"],
    },
    "Design": {
        "core": ["Color Theory", "Typography", "Layout", "Adobe Photoshop", "UI Basics"],
        "advanced": ["Figma", "Adobe XD", "Sketch", "UX Research", "Prototyping",
                     "Interaction Design", "Design Systems", "Motion Graphics", "3D Design"],
    },
    "Personal Development": {
        "core": ["Time Management", "Goal Setting", "Communication", "Critical Thinking"],
        "advanced": ["Public Speaking", "Emotional Intelligence", "Mindfulness",
                     "Speed Reading", "Memory Techniques", "Negotiation", "Creativity"],
    },
}

# Course title templates for realistic names
TITLE_TEMPLATES = {
    "Data Science": [
        "Introduction to {skill}", "Applied {skill} for Data Science",
        "{skill} Masterclass", "Practical {skill} with Python",
        "Complete {skill} Course", "{skill}: From Zero to Hero",
        "Advanced {skill} Techniques", "{skill} for Data Analysts",
        "Professional {skill} Certificate", "Hands-on {skill}",
    ],
    "Machine Learning": [
        "Deep {skill}", "Complete {skill} Bootcamp",
        "Introduction to {skill}", "{skill} with Python",
        "{skill} Fundamentals", "Mastering {skill}",
        "Applied {skill}", "{skill} for Practitioners",
        "Professional {skill}", "Hands-on {skill} Projects",
    ],
    "Web Development": [
        "The Complete {skill} Course", "{skill} from Scratch",
        "Build Modern Web Apps with {skill}", "{skill} Bootcamp",
        "Full-Stack {skill}", "Advanced {skill} Development",
        "Master {skill}", "Professional {skill}",
        "{skill} for Web Developers", "Learn {skill} by Building Projects",
    ],
}

CERTIFICATION_TYPES = [
    "Professional Certificate", "Course Certificate",
    "MicroCredential", "Specialization Certificate",
    "Nanodegree", "None", "None", "None",
]

INSTRUCTOR_FIRST = [
    "Andrew", "Sarah", "David", "Maria", "James", "Emily",
    "Robert", "Lisa", "Michael", "Jennifer", "Daniel", "Rachel",
    "Chris", "Anna", "Kevin", "Laura", "Alex", "Nina",
]
INSTRUCTOR_LAST = [
    "Ng", "Smith", "Johnson", "Williams", "Brown", "Jones",
    "Davis", "Miller", "Wilson", "Moore", "Taylor", "Anderson",
    "Thomas", "Jackson", "White", "Harris", "Martin", "Garcia",
]


def _generate_price(platform_info, level):
    """Generate realistic price based on platform and level."""
    if platform_info["free_prob"] > random.random():
        return 0.0

    name = platform_info["name"]
    if name == "Udemy":
        base = np.random.uniform(9.99, 199.99)
    elif name == "Udacity":
        base = np.random.choice([0, 399, 249, 199])
    elif name in ("LinkedIn Learning", "Pluralsight"):
        base = np.random.uniform(19.99, 49.99)
    elif name == "Skillshare":
        base = np.random.uniform(9.99, 32.00)
    elif name == "Codecademy":
        base = np.random.choice([0, 19.99, 29.99, 39.99])
    else:
        base = np.random.uniform(0, 99.99)

    if level == "Advanced":
        base *= 1.25
    elif level == "Beginner":
        base *= 0.85

    return round(float(base), 2)


def _generate_skills(subject, level):
    """Generate skills_covered list based on subject and level."""
    info = SUBJECT_SKILLS.get(subject, SUBJECT_SKILLS["Data Science"])

    if level == "Beginner":
        n_core = random.randint(2, 4)
        skills = random.sample(info["core"], min(n_core, len(info["core"])))
    elif level == "Intermediate":
        n_core = random.randint(2, 3)
        n_adv = random.randint(1, 3)
        skills = random.sample(info["core"], min(n_core, len(info["core"])))
        skills += random.sample(info["advanced"], min(n_adv, len(info["advanced"])))
    else:
        n_core = random.randint(1, 2)
        n_adv = random.randint(3, 5)
        skills = random.sample(info["core"], min(n_core, len(info["core"])))
        skills += random.sample(info["advanced"], min(n_adv, len(info["advanced"])))

    return ", ".join(skills)


def _generate_prerequisites(subject, level):
    """Generate prerequisites based on level."""
    if level == "Beginner":
        return "None"
    elif level == "Intermediate":
        info = SUBJECT_SKILLS.get(subject, SUBJECT_SKILLS["Data Science"])
        prereqs = random.sample(info["core"], min(2, len(info["core"])))
        return ", ".join(prereqs)
    else:
        info = SUBJECT_SKILLS.get(subject, SUBJECT_SKILLS["Data Science"])
        prereqs = random.sample(info["core"], min(3, len(info["core"])))
        prereqs += random.sample(info["advanced"][:3], min(1, len(info["advanced"][:3])))
        return ", ".join(prereqs)


def _generate_title(subject, skill, level, idx):
    """Generate a realistic course title."""
    templates = TITLE_TEMPLATES.get(subject, [
        "Introduction to {skill}", "Complete {skill} Course",
        "{skill} Masterclass", "{skill} Fundamentals",
        "Advanced {skill}", "{skill} for Professionals",
        "Practical {skill}", "Mastering {skill}",
        "{skill}: Complete Guide", "Learn {skill}",
    ])
    template = random.choice(templates)
    title = template.format(skill=skill)

    # Add level indicator sometimes
    if random.random() < 0.3:
        title += f" ({level})"

    return title


def generate_courses(n_courses: int = 20_000) -> pd.DataFrame:
    """Generate 20,000+ courses with rich metadata."""
    random.seed(42)
    np.random.seed(42)

    # Start with curated real courses
    curated = get_courses()
    n_real = len(curated)
    n_simulated = n_courses - n_real

    data = {
        "course_id": [], "title": [], "subject": [], "level": [],
        "language": [], "platform": [], "url": [], "price_usd": [],
        "duration_hours": [], "rating": [], "skills_covered": [],
        "prerequisites": [], "certification_type": [],
        "instructor": [], "enrollment_count": [], "review_count": [],
    }

    # Add curated courses
    for i, course in enumerate(curated, start=1):
        subject = course.get("subject", random.choice(SUBJECTS))
        level = course.get("level", random.choice(LEVELS))

        data["course_id"].append(i)
        data["title"].append(course["title"])
        data["subject"].append(subject)
        data["level"].append(level)
        data["language"].append(course.get("language", "English"))
        data["platform"].append(course.get("platform", "Coursera"))
        data["url"].append(course.get("url", ""))
        data["price_usd"].append(course.get("price_usd", 0))
        data["duration_hours"].append(course.get("duration_hours", 20))
        data["rating"].append(course.get("rating", 4.5))
        data["skills_covered"].append(_generate_skills(subject, level))
        data["prerequisites"].append(_generate_prerequisites(subject, level))
        data["certification_type"].append(random.choice(CERTIFICATION_TYPES))
        data["instructor"].append(f"{random.choice(INSTRUCTOR_FIRST)} {random.choice(INSTRUCTOR_LAST)}")
        data["enrollment_count"].append(int(np.random.lognormal(8, 1.5)))
        data["review_count"].append(int(np.random.lognormal(5, 1.5)))

    # Generate simulated courses
    for i in range(n_real + 1, n_courses + 1):
        subject = random.choice(SUBJECTS)
        level = np.random.choice(LEVELS, p=[0.45, 0.35, 0.20])
        platform_info = random.choice(PLATFORMS_INFO)
        language = np.random.choice(LANGUAGES, p=[0.65, 0.08, 0.05, 0.04, 0.06, 0.04, 0.03, 0.03, 0.02])

        # Pick a skill for the title
        info = SUBJECT_SKILLS.get(subject, SUBJECT_SKILLS["Data Science"])
        all_skills = info["core"] + info["advanced"]
        skill = random.choice(all_skills)
        title = _generate_title(subject, skill, level, i)

        slug = title.lower().replace(" ", "-").replace("(", "").replace(")", "").replace(":", "")[:60]
        url = platform_info["base_url"] + slug

        price = _generate_price(platform_info, level)
        duration = round(float(np.random.lognormal(2.5, 0.8)), 1)
        duration = min(max(duration, 1.0), 200.0)

        # Rating: slight platform bias
        base_rating = np.random.normal(4.15, 0.45)
        base_rating += platform_info["trust"] * 0.1 - 0.08
        rating = round(float(np.clip(base_rating, 2.0, 5.0)), 2)

        enrollment = int(np.random.lognormal(7.5, 2.0))
        review = int(enrollment * np.random.uniform(0.02, 0.15))

        data["course_id"].append(i)
        data["title"].append(title)
        data["subject"].append(subject)
        data["level"].append(level)
        data["language"].append(language)
        data["platform"].append(platform_info["name"])
        data["url"].append(url)
        data["price_usd"].append(price)
        data["duration_hours"].append(duration)
        data["rating"].append(rating)
        data["skills_covered"].append(_generate_skills(subject, level))
        data["prerequisites"].append(_generate_prerequisites(subject, level))
        data["certification_type"].append(random.choice(CERTIFICATION_TYPES))
        data["instructor"].append(f"{random.choice(INSTRUCTOR_FIRST)} {random.choice(INSTRUCTOR_LAST)}")
        data["enrollment_count"].append(enrollment)
        data["review_count"].append(review)

    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════
# LEARNER GENERATION — 10,000 learners with rich profiles
# ══════════════════════════════════════════════════════════

def generate_learners(n_learners: int = 10_000) -> pd.DataFrame:
    """Generate 10,000 learners with career goals, known skills, and budget preferences."""
    random.seed(123)
    np.random.seed(123)

    goals = ["Career change", "Skill upgrade", "Exam preparation",
             "University support", "Personal interest"]

    education_levels = ["Secondary", "Diploma", "Undergraduate", "Graduate", "Postgraduate"]
    experience_levels = ["None", "Basic", "Intermediate", "Advanced"]
    budget_prefs = ["free", "low", "medium", "any"]
    career_stages = ["Student", "Entry-level", "Mid-career", "Senior", "Career changer"]
    target_roles = [
        "Data Scientist", "ML Engineer", "Web Developer", "Mobile Developer",
        "Cloud Architect", "Cybersecurity Analyst", "Business Analyst",
        "Data Analyst", "Full-Stack Developer", "DevOps Engineer",
        "UX Designer", "Product Manager", "",
    ]

    data = {
        "learner_id": [], "age": [], "country": [], "education_level": [],
        "experience_level": [], "primary_goal": [], "preferred_subject": [],
        "preferred_level": [], "weekly_hours": [], "learning_style": [],
        "budget_preference": [], "career_stage": [], "known_skills": [],
        "target_role": [],
    }

    countries = [
        "Sri Lanka", "India", "United Kingdom", "United States", "Canada",
        "Australia", "Germany", "France", "Singapore", "Other",
    ]
    country_probs = [0.35, 0.20, 0.10, 0.10, 0.05, 0.04, 0.03, 0.03, 0.03, 0.07]

    learning_styles = ["Visual", "Hands-on", "Reading", "Video", "Mixed"]

    for i in range(1, n_learners + 1):
        age = int(np.clip(np.random.normal(27, 7), 16, 65))
        country = np.random.choice(countries, p=country_probs)
        education_level = np.random.choice(education_levels, p=[0.15, 0.15, 0.35, 0.25, 0.10])
        experience_level = np.random.choice(experience_levels, p=[0.25, 0.35, 0.25, 0.15])
        primary_goal = random.choice(goals)
        preferred_subject = random.choice(SUBJECTS)
        preferred_level = np.random.choice(LEVELS, p=[0.50, 0.35, 0.15])
        weekly_hours = round(float(np.clip(np.random.lognormal(1.8, 0.7), 1, 40)), 1)
        learning_style = random.choice(learning_styles)
        budget_preference = np.random.choice(budget_prefs, p=[0.30, 0.25, 0.25, 0.20])
        career_stage = random.choice(career_stages)
        target_role = random.choice(target_roles)

        # Generate known skills based on experience level
        info = SUBJECT_SKILLS.get(preferred_subject, SUBJECT_SKILLS["Data Science"])
        if experience_level == "None":
            known_skills = ""
        elif experience_level == "Basic":
            known_skills = ", ".join(random.sample(info["core"], min(2, len(info["core"]))))
        elif experience_level == "Intermediate":
            known_skills = ", ".join(
                random.sample(info["core"], min(3, len(info["core"]))) +
                random.sample(info["advanced"], min(1, len(info["advanced"])))
            )
        else:
            known_skills = ", ".join(
                random.sample(info["core"], min(4, len(info["core"]))) +
                random.sample(info["advanced"], min(3, len(info["advanced"])))
            )

        data["learner_id"].append(i)
        data["age"].append(age)
        data["country"].append(country)
        data["education_level"].append(education_level)
        data["experience_level"].append(experience_level)
        data["primary_goal"].append(primary_goal)
        data["preferred_subject"].append(preferred_subject)
        data["preferred_level"].append(preferred_level)
        data["weekly_hours"].append(weekly_hours)
        data["learning_style"].append(learning_style)
        data["budget_preference"].append(budget_preference)
        data["career_stage"].append(career_stage)
        data["known_skills"].append(known_skills)
        data["target_role"].append(target_role)

    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════
# INTERACTION GENERATION — 100,000+ with realistic patterns
# ══════════════════════════════════════════════════════════

def derive_implicit_rating(progress: float) -> float:
    """Derive implicit rating from progress percentage."""
    if progress <= 20:
        return round(np.random.uniform(1.0, 2.5), 2)
    elif progress <= 40:
        return round(np.random.uniform(2.0, 3.5), 2)
    elif progress <= 60:
        return round(np.random.uniform(3.0, 4.0), 2)
    elif progress <= 80:
        return round(np.random.uniform(3.5, 4.5), 2)
    else:
        return round(np.random.uniform(4.0, 5.0), 2)


def generate_interactions(
    courses: pd.DataFrame,
    learners: pd.DataFrame,
    n_interactions: int = 100_000,
) -> pd.DataFrame:
    """Generate 100,000+ interactions with realistic temporal patterns."""
    random.seed(999)
    np.random.seed(999)

    course_ids = courses["course_id"].values
    course_subjects = courses.set_index("course_id")["subject"].to_dict()
    learner_ids = learners["learner_id"].values
    learner_subjects = learners.set_index("learner_id")["preferred_subject"].to_dict()

    start_date = datetime(2023, 1, 1)
    end_date = datetime(2026, 3, 1)
    days_range = (end_date - start_date).days

    event_types = ["view", "click", "enrol", "complete", "bookmark"]
    event_probs = [0.40, 0.25, 0.15, 0.10, 0.10]

    data = {
        "interaction_id": [], "learner_id": [], "course_id": [],
        "event_type": [], "progress": [], "rating": [],
        "implicit_rating": [], "timestamp": [], "session_duration": [],
    }

    for i in range(1, n_interactions + 1):
        learner_id = int(np.random.choice(learner_ids))
        learner_subject = learner_subjects.get(learner_id, "Data Science")

        # 60% chance course is in learner's preferred subject (realistic bias)
        if random.random() < 0.60:
            subject_courses = courses[courses["subject"] == learner_subject]["course_id"].values
            if len(subject_courses) > 0:
                course_id = int(np.random.choice(subject_courses))
            else:
                course_id = int(np.random.choice(course_ids))
        else:
            course_id = int(np.random.choice(course_ids))

        event_type = np.random.choice(event_types, p=event_probs)

        # Progress depends on event type
        if event_type == "view":
            progress = np.random.uniform(0, 10)
            session_duration = int(np.random.exponential(120))
        elif event_type == "click":
            progress = np.random.uniform(0, 5)
            session_duration = int(np.random.exponential(30))
        elif event_type == "enrol":
            progress = np.random.uniform(5, 50)
            session_duration = int(np.random.exponential(300))
        elif event_type == "complete":
            progress = np.random.uniform(85, 100)
            session_duration = int(np.random.exponential(600))
        else:  # bookmark
            progress = 0
            session_duration = int(np.random.exponential(15))

        # Rating only for completed courses
        rating = ""
        if event_type == "complete" and random.random() < 0.7:
            rating = round(float(np.clip(np.random.normal(4.2, 0.6), 1.0, 5.0)), 1)

        implicit_rating = derive_implicit_rating(progress)

        # Temporal patterns: more interactions on weekdays, recent months
        day_offset = int(np.random.beta(2, 5) * days_range)  # bias towards recent
        dt = start_date + timedelta(days=day_offset)

        # Add time of day (more activity in evening)
        hour = int(np.clip(np.random.normal(18, 4), 6, 23))
        minute = random.randint(0, 59)
        dt = dt.replace(hour=hour, minute=minute)

        data["interaction_id"].append(i)
        data["learner_id"].append(learner_id)
        data["course_id"].append(course_id)
        data["event_type"].append(event_type)
        data["progress"].append(round(progress, 1))
        data["rating"].append(rating)
        data["implicit_rating"].append(implicit_rating)
        data["timestamp"].append(dt.isoformat())
        data["session_duration"].append(session_duration)

    return pd.DataFrame(data)


# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════

def main():
    ensure_data_dir()

    print("=" * 60)
    print("CourseCompass - Dataset Generation v2.0")
    print("=" * 60)

    print("\n[COURSES] Generating 20,000 courses...")
    courses = generate_courses(20_000)
    courses.to_csv(COURSES_PATH, index=False)
    print(f"   [OK] Saved {len(courses)} courses to {COURSES_PATH}")
    print(f"   Subjects: {courses['subject'].nunique()}")
    print(f"   Platforms: {courses['platform'].nunique()}")
    print(f"   Levels: {courses['level'].value_counts().to_dict()}")
    print(f"   Free courses: {(courses['price_usd'] == 0).sum()}")
    print(f"   Avg skills per course: {courses['skills_covered'].str.split(',').str.len().mean():.1f}")

    print("\n[LEARNERS] Generating 10,000 learners...")
    learners = generate_learners(10_000)
    learners.to_csv(LEARNERS_PATH, index=False)
    print(f"   [OK] Saved {len(learners)} learners to {LEARNERS_PATH}")
    print(f"   Countries: {learners['country'].nunique()}")
    print(f"   Target roles: {learners['target_role'].nunique()}")

    print("\n[INTERACTIONS] Generating 100,000 interactions...")
    interactions = generate_interactions(courses, learners, 100_000)
    interactions.to_csv(INTERACTIONS_PATH, index=False)
    print(f"   [OK] Saved {len(interactions)} interactions to {INTERACTIONS_PATH}")
    print(f"   Event types: {interactions['event_type'].value_counts().to_dict()}")
    print(f"   Active learners: {interactions['learner_id'].nunique()}")
    print(f"   Courses interacted: {interactions['course_id'].nunique()}")

    print("\n" + "=" * 60)
    print("[DONE] Dataset generation complete!")
    print(f"   Total files: 3 ({COURSES_PATH}, {LEARNERS_PATH}, {INTERACTIONS_PATH})")
    print("=" * 60)


if __name__ == "__main__":
    main()

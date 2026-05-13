"""
CourseCompass — LangChain AI Agent Tools v2.0
10 custom tools for the ReAct agent — course search, recommendations,
study plans, Q&A, career analysis, and more.
"""

import json
import pandas as pd
from typing import Optional
from langchain.tools import tool
from pathlib import Path


# ──────────────────────────────────────────────
# TOOL 1: Course Search  (FAISS semantic search)
# ──────────────────────────────────────────────
@tool
def course_search(query: str) -> str:
    """Search the course database using semantic similarity. Use this when the user wants to FIND or SEARCH for courses by topic, keyword, or description. Returns top matching courses with title, platform, rating, price, and URL."""
    try:
        from utils.vector_store import VectorStore
        from recommender.utils import load_courses

        vs = VectorStore()
        if not vs.load():
            courses = load_courses()
            vs.build_index(courses)

        results = vs.search_by_text(query, top_n=8)
        if not results:
            return json.dumps({"message": "No courses found matching your query.", "courses": []})

        courses = load_courses()
        courses["course_id"] = courses["course_id"].astype(str)
        rec_ids = [r[0] for r in results]
        scores = {r[0]: r[1] for r in results}

        matched = courses[courses["course_id"].isin(rec_ids)].copy()
        matched["relevance_score"] = matched["course_id"].map(scores)
        matched = matched.sort_values("relevance_score", ascending=False)

        out = []
        for _, row in matched.head(8).iterrows():
            out.append({
                "course_id": str(row["course_id"]),
                "title": row["title"],
                "platform": row.get("platform", ""),
                "subject": row.get("subject", ""),
                "difficulty": row.get("level", row.get("difficulty", "")),
                "rating": float(row.get("rating", 0)),
                "price": float(row.get("price_usd", row.get("price", 0))),
                "duration_hours": float(row.get("duration_hours", 0)),
                "url": row.get("url", ""),
                "skills_covered": str(row.get("skills_covered", ""))[:100],
                "relevance": round(float(scores.get(str(row["course_id"]), 0)), 3),
            })
        return json.dumps({"courses": out, "total_found": len(out)})
    except Exception as e:
        return json.dumps({"error": str(e), "courses": []})


# ──────────────────────────────────────────────
# TOOL 2: Recommendation Engine
# ──────────────────────────────────────────────
@tool
def get_recommendations(profile_json: str) -> str:
    """Generate personalized course recommendations using the 8-layer ML pipeline. Input MUST be a JSON string with keys: preferred_subject, preferred_level, weekly_hours, primary_goal. Use this when the user asks for personalized recommendations or says what they want to learn."""
    try:
        profile = json.loads(profile_json)
        from utils.data_loader import load_courses, load_interactions
        from models.hybrid import get_hybrid_recommendations

        courses_df = load_courses()
        interactions_df = load_interactions()

        recs = get_hybrid_recommendations(courses_df, interactions_df, profile, top_n=10)

        if recs is None or recs.empty:
            return json.dumps({"message": "No recommendations found for this profile.", "recommendations": []})

        out = []
        for _, row in recs.iterrows():
            out.append({
                "title": row.get("title", ""),
                "platform": row.get("platform", ""),
                "subject": row.get("subject", ""),
                "difficulty": row.get("difficulty", ""),
                "rating": float(row.get("rating", 0)),
                "price": float(row.get("price", 0)),
                "duration_hours": float(row.get("duration_hours", 0)),
                "hybrid_score": round(float(row.get("hybrid_score", 0)), 3),
                "suitability": row.get("suitability", "Medium"),
                "completion_likelihood": round(float(row.get("completion_likelihood", 0.5)), 2),
                "explanation": row.get("explanation", ""),
                "url": row.get("url", ""),
            })
        return json.dumps({"recommendations": out, "total": len(out)})
    except Exception as e:
        return json.dumps({"error": str(e), "recommendations": []})


# ──────────────────────────────────────────────
# TOOL 3: Web Search (Tavily — live internet)
# ──────────────────────────────────────────────
@tool
def web_search(query: str) -> str:
    """Search the internet for ANY real-time or current information. Use this tool when the user asks about:
    - Current events, news, or recent happenings (e.g., 'current president of Sri Lanka')
    - Real-time data like prices, statistics, or scores
    - Any factual question you're not 100% sure about
    - Trending topics, new technologies, or recent developments
    - Course prices, platform updates, or new course releases
    - ANY question where up-to-date information is important
    Always prefer using this tool over guessing when accuracy matters."""
    try:
        import os
        from dotenv import load_dotenv
        load_dotenv()
        tavily_key = os.getenv("TAVILY_API_KEY")
        if not tavily_key:
            return json.dumps({"error": "Web search unavailable — no Tavily API key configured."})

        from tavily import TavilyClient
        client = TavilyClient(api_key=tavily_key)
        response = client.search(query=query, search_depth="advanced", max_results=5)

        results = []
        for r in response.get("results", []):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")[:500],
                "score": r.get("score", 0),
            })
        return json.dumps({"results": results, "query": query})
    except Exception as e:
        return json.dumps({"error": str(e), "results": []})


# ──────────────────────────────────────────────
# TOOL 4: Learning Path Generator
# ──────────────────────────────────────────────
@tool
def generate_learning_path(goal_json: str) -> str:
    """Generate a structured learning path for a career goal. Input MUST be JSON with keys: target_role (e.g. 'Data Scientist'), current_level ('Beginner'/'Intermediate'/'Advanced'), weekly_hours (int). Use when user asks to build a curriculum, learning path, or roadmap."""
    try:
        params = json.loads(goal_json)
        from models.learning_path import LearningPathGenerator
        from utils.data_loader import load_courses

        courses_df = load_courses()
        generator = LearningPathGenerator(courses_df)
        path = generator.generate(
            target_role=params.get("target_role", "Data Scientist"),
            current_level=params.get("current_level", "Beginner"),
            weekly_hours=params.get("weekly_hours", 10),
        )
        return json.dumps(path)
    except Exception as e:
        return json.dumps({"error": str(e), "steps": []})


# ──────────────────────────────────────────────
# TOOL 5: Course Comparison
# ──────────────────────────────────────────────
@tool
def compare_courses(course_query: str) -> str:
    """Compare courses side by side. Input should describe which courses to compare, e.g. 'machine learning courses on Coursera vs Udemy' or specific course names. Use when user wants to compare options."""
    try:
        from utils.vector_store import VectorStore
        from recommender.utils import load_courses

        vs = VectorStore()
        if not vs.load():
            courses = load_courses()
            vs.build_index(courses)

        results = vs.search_by_text(course_query, top_n=6)
        courses = load_courses()
        courses["course_id"] = courses["course_id"].astype(str)
        rec_ids = [r[0] for r in results]
        matched = courses[courses["course_id"].isin(rec_ids)]

        comparison = []
        for _, row in matched.iterrows():
            comparison.append({
                "title": row["title"],
                "platform": row.get("platform", ""),
                "subject": row.get("subject", ""),
                "difficulty": row.get("level", row.get("difficulty", "")),
                "rating": float(row.get("rating", 0)),
                "price": float(row.get("price_usd", row.get("price", 0))),
                "duration_hours": float(row.get("duration_hours", 0)),
                "url": row.get("url", ""),
                "skills_covered": row.get("skills_covered", ""),
                "certification_type": row.get("certification_type", ""),
            })
        return json.dumps({"comparison": comparison, "note": "Sorted by relevance for easy comparison"})
    except Exception as e:
        return json.dumps({"error": str(e), "comparison": []})


# ──────────────────────────────────────────────
# TOOL 6: Skill Gap Analyzer
# ──────────────────────────────────────────────
@tool
def analyze_skill_gap(profile_json: str) -> str:
    """Analyze the skill gap between a learner's current skills and their target role. Input MUST be JSON with keys: target_role, current_level, known_skills (optional list). Use when user asks what skills they need or what gaps they have."""
    try:
        params = json.loads(profile_json)
        target_role = params.get("target_role", "Data Scientist")

        ROLE_SKILLS = {
            "Data Scientist": ["Python", "Statistics", "Machine Learning", "SQL", "Data Visualization",
                               "Deep Learning", "NLP", "Feature Engineering", "A/B Testing", "Big Data"],
            "ML Engineer": ["Python", "Machine Learning", "Deep Learning", "MLOps", "Docker",
                            "Kubernetes", "TensorFlow", "PyTorch", "API Development", "Cloud Computing"],
            "Web Developer": ["HTML", "CSS", "JavaScript", "React", "Node.js", "SQL",
                              "REST APIs", "Git", "TypeScript", "MongoDB"],
            "Cloud Architect": ["AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
                                "Networking", "Security", "CI/CD", "Microservices"],
            "Data Analyst": ["SQL", "Excel", "Python", "Data Visualization", "Statistics",
                             "Tableau", "Power BI", "Data Cleaning", "Reporting", "Business Intelligence"],
            "Cybersecurity Analyst": ["Network Security", "Ethical Hacking", "SIEM", "Incident Response",
                                      "Penetration Testing", "Cryptography", "Firewalls", "Risk Assessment",
                                      "Compliance", "Security Monitoring"],
            "Mobile Developer": ["Swift", "Kotlin", "React Native", "Flutter", "UI/UX",
                                 "REST APIs", "Firebase", "Git", "App Store Deployment", "Testing"],
            "Business Analyst": ["SQL", "Excel", "Data Visualization", "Requirements Gathering",
                                 "Agile", "Stakeholder Management", "Reporting", "Process Mapping",
                                 "Business Intelligence", "Communication"],
        }

        required = ROLE_SKILLS.get(target_role, ROLE_SKILLS["Data Scientist"])
        known = [s.strip() for s in params.get("known_skills", [])]
        missing = [s for s in required if s not in known]
        coverage = len(known) / max(len(required), 1) * 100

        return json.dumps({
            "target_role": target_role,
            "required_skills": required,
            "known_skills": known,
            "missing_skills": missing,
            "skill_coverage_percent": round(coverage, 1),
            "priority_skills": missing[:5],
            "recommendation": f"Focus on learning: {', '.join(missing[:3])} first."
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ──────────────────────────────────────────────
# TOOL 7: Course Detail Lookup
# ──────────────────────────────────────────────
@tool
def get_course_detail(course_identifier: str) -> str:
    """Get full details about a specific course by ID or title. Use when the user asks about a specific course, wants more info, or asks 'tell me about course X'."""
    try:
        from recommender.utils import load_courses

        courses = load_courses()
        courses["course_id"] = courses["course_id"].astype(str)

        match = courses[courses["course_id"] == str(course_identifier)]
        if match.empty:
            match = courses[courses["title"].str.contains(course_identifier, case=False, na=False)]

        if match.empty:
            return json.dumps({"error": f"Course '{course_identifier}' not found."})

        row = match.iloc[0]
        detail = {
            "course_id": str(row["course_id"]),
            "title": row["title"],
            "platform": row.get("platform", ""),
            "subject": row.get("subject", ""),
            "difficulty": row.get("level", row.get("difficulty", "")),
            "rating": float(row.get("rating", 0)),
            "price": float(row.get("price_usd", row.get("price", 0))),
            "duration_hours": float(row.get("duration_hours", 0)),
            "language": row.get("language", "English"),
            "url": row.get("url", ""),
            "skills_covered": row.get("skills_covered", ""),
            "prerequisites": row.get("prerequisites", "None"),
            "certification_type": row.get("certification_type", ""),
            "enrollment_count": int(row.get("enrollment_count", 0)),
            "instructor": row.get("instructor", ""),
        }
        return json.dumps(detail)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ──────────────────────────────────────────────
# TOOL 8: Explain Recommendation
# ──────────────────────────────────────────────
@tool
def explain_recommendation(course_and_profile_json: str) -> str:
    """Explain WHY a specific course was recommended to a user. Input MUST be JSON with keys: course_title, preferred_subject, preferred_level, primary_goal. Use when user asks 'why was this recommended?' or 'explain this recommendation'."""
    try:
        params = json.loads(course_and_profile_json)
        course_title = params.get("course_title", "")
        profile = {
            "preferred_subject": params.get("preferred_subject", ""),
            "preferred_level": params.get("preferred_level", "Beginner"),
            "primary_goal": params.get("primary_goal", "Skill Improvement"),
        }

        from recommender.utils import load_courses
        courses = load_courses()
        match = courses[courses["title"].str.contains(course_title, case=False, na=False)]

        if match.empty:
            return json.dumps({"explanation": f"Could not find course '{course_title}' in our database."})

        course = match.iloc[0]

        reasons = []
        if course.get("subject", "") == profile["preferred_subject"]:
            reasons.append(f"✅ Subject Match: This course is in {course['subject']}, which matches your preferred subject.")
        else:
            reasons.append(f"🔄 Cross-domain Discovery: This {course.get('subject', '')} course may complement your {profile['preferred_subject']} skills.")

        level_map = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
        course_level = level_map.get(course.get("level", course.get("difficulty", "Beginner")), 0)
        user_level = level_map.get(profile["preferred_level"], 0)
        if course_level == user_level:
            reasons.append("✅ Difficulty Alignment: The course difficulty matches your current level perfectly.")
        elif course_level == user_level + 1:
            reasons.append("🚀 Stretch Goal: This course is one level above yours — great for growth.")
        elif course_level < user_level:
            reasons.append("📚 Foundation Reinforcement: Good for strengthening fundamentals.")

        rating = float(course.get("rating", 0))
        if rating >= 4.5:
            reasons.append(f"⭐ Highly Rated: {rating}/5 rating from learners.")
        elif rating >= 4.0:
            reasons.append(f"⭐ Well Reviewed: {rating}/5 rating.")

        price = float(course.get("price_usd", course.get("price", 0)))
        if price == 0:
            reasons.append("💚 Free Course: No financial barrier to starting.")
        else:
            reasons.append(f"💰 Investment: ${price} — competitive pricing for this quality.")

        platform = course.get("platform", "")
        if platform:
            reasons.append(f"🏢 Trusted Platform: Offered on {platform}.")

        return json.dumps({
            "course_title": course["title"],
            "explanation_reasons": reasons,
            "summary": " | ".join(reasons[:3]),
            "enroll_url": course.get("url", ""),
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ──────────────────────────────────────────────
# TOOL 9: Create Study Plan (NEW)
# ──────────────────────────────────────────────
@tool
def create_study_plan(plan_params_json: str) -> str:
    """Create a structured weekly study plan for a learner. Input MUST be JSON with keys: topic (e.g. 'Python', 'Machine Learning'), duration_weeks (int, 1-12), weekly_hours (int), current_level ('Beginner'/'Intermediate'/'Advanced'). Use when user asks to create a study plan, schedule, or learning timeline."""
    try:
        params = json.loads(plan_params_json)
        topic = params.get("topic", "Python")
        weeks = min(int(params.get("duration_weeks", 4)), 12)
        weekly_hours = int(params.get("weekly_hours", 10))
        level = params.get("current_level", "Beginner")

        # Topic-specific study modules
        TOPIC_MODULES = {
            "Python": {
                "Beginner": ["Python Basics & Setup", "Variables & Data Types", "Control Flow (if/else, loops)",
                             "Functions & Modules", "Lists, Tuples, Dictionaries", "File I/O",
                             "Error Handling", "OOP Basics", "Libraries (NumPy, Pandas)", "Mini Projects"],
                "Intermediate": ["Advanced OOP", "Decorators & Generators", "Data Manipulation with Pandas",
                                 "Data Visualization", "API Development", "Database Integration",
                                 "Testing (pytest)", "Concurrency", "Package Development", "Portfolio Project"],
                "Advanced": ["Design Patterns", "Metaclasses & Descriptors", "Performance Optimization",
                             "Async Programming", "C Extensions", "MLOps with Python",
                             "System Design", "Open Source Contribution", "Advanced Testing", "Production Deployment"],
            },
            "Machine Learning": {
                "Beginner": ["What is ML? Types of Learning", "Python for ML (NumPy, Pandas)", "Data Preprocessing",
                             "Linear Regression", "Logistic Regression", "Decision Trees", "Model Evaluation Metrics",
                             "Cross-Validation", "Feature Engineering Basics", "First ML Project"],
                "Intermediate": ["Ensemble Methods (Random Forest, XGBoost)", "SVM & Kernel Methods", "Clustering (K-Means, DBSCAN)",
                                 "Dimensionality Reduction (PCA)", "Feature Selection", "Hyperparameter Tuning",
                                 "Pipeline Building", "Model Deployment Basics", "Time Series Analysis", "Kaggle Competition"],
                "Advanced": ["Deep Learning Fundamentals", "CNNs for Computer Vision", "RNNs & Transformers for NLP",
                             "GANs & Generative Models", "Reinforcement Learning", "MLOps & Model Monitoring",
                             "AutoML", "Federated Learning", "Research Paper Implementation", "End-to-End ML System"],
            },
            "Data Science": {
                "Beginner": ["Data Science Overview", "Python/R Basics", "Statistics Fundamentals",
                             "Data Collection & Cleaning", "Exploratory Data Analysis", "Data Visualization (Matplotlib, Seaborn)",
                             "SQL Basics", "Probability", "Hypothesis Testing", "First Data Science Project"],
                "Intermediate": ["Advanced Statistics", "Machine Learning for DS", "A/B Testing",
                                 "SQL Advanced Queries", "Dashboard Building (Tableau/Power BI)", "Web Scraping",
                                 "NLP Basics", "Time Series", "Big Data Concepts", "Portfolio Project"],
                "Advanced": ["Causal Inference", "Bayesian Statistics", "Deep Learning for DS",
                             "Experiment Design", "Production ML Systems", "Data Engineering",
                             "MLOps", "Research Methods", "Business Case Studies", "Capstone Project"],
            },
            "Web Development": {
                "Beginner": ["HTML Fundamentals", "CSS Styling & Layout", "JavaScript Basics",
                             "DOM Manipulation", "Responsive Design", "Git & Version Control",
                             "CSS Flexbox & Grid", "JavaScript ES6+", "Basic APIs (fetch)", "First Website"],
                "Intermediate": ["React/Vue Fundamentals", "Node.js & Express", "Database (MongoDB/PostgreSQL)",
                                 "REST API Design", "Authentication", "State Management",
                                 "Testing", "Deployment", "TypeScript", "Full-Stack Project"],
                "Advanced": ["System Design", "Microservices", "GraphQL", "CI/CD Pipelines",
                             "Performance Optimization", "Security Best Practices", "Serverless Architecture",
                             "WebSockets", "Docker & Kubernetes", "Production App"],
            },
        }

        # Default modules for topics not in our map
        default_modules = [f"Week {i+1}: {topic} Study Block {i+1}" for i in range(10)]

        # Get relevant modules
        topic_key = None
        for key in TOPIC_MODULES:
            if key.lower() in topic.lower() or topic.lower() in key.lower():
                topic_key = key
                break

        if topic_key:
            modules = TOPIC_MODULES[topic_key].get(level, TOPIC_MODULES[topic_key]["Beginner"])
        else:
            modules = default_modules

        # Build weekly plan
        plan = {
            "topic": topic,
            "level": level,
            "total_weeks": weeks,
            "weekly_hours": weekly_hours,
            "total_hours": weeks * weekly_hours,
            "weeks": [],
        }

        modules_per_week = max(1, len(modules) // weeks)
        module_idx = 0

        for week_num in range(1, weeks + 1):
            week_modules = []
            for _ in range(modules_per_week):
                if module_idx < len(modules):
                    week_modules.append(modules[module_idx])
                    module_idx += 1

            # Add any remaining modules to the last week
            if week_num == weeks:
                while module_idx < len(modules):
                    week_modules.append(modules[module_idx])
                    module_idx += 1

            plan["weeks"].append({
                "week": week_num,
                "topics": week_modules,
                "hours": weekly_hours,
                "focus": week_modules[0] if week_modules else f"{topic} study",
            })

        # Find related courses
        try:
            from utils.vector_store import VectorStore
            from recommender.utils import load_courses

            vs = VectorStore()
            if not vs.load():
                courses = load_courses()
                vs.build_index(courses)

            results = vs.search_by_text(f"{topic} {level}", top_n=3)
            courses = load_courses()
            courses["course_id"] = courses["course_id"].astype(str)
            rec_ids = [r[0] for r in results]
            matched = courses[courses["course_id"].isin(rec_ids)]

            plan["recommended_courses"] = []
            for _, row in matched.head(3).iterrows():
                plan["recommended_courses"].append({
                    "title": row["title"],
                    "platform": row.get("platform", ""),
                    "url": row.get("url", ""),
                    "rating": float(row.get("rating", 0)),
                })
        except Exception:
            plan["recommended_courses"] = []

        return json.dumps(plan)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ──────────────────────────────────────────────
# TOOL 10: Answer Learning Question (NEW)
# ──────────────────────────────────────────────
@tool
def answer_learning_question(question: str) -> str:
    """Answer a study or learning question by searching our course database and the web. Use this when the user asks conceptual questions like 'what is machine learning?', 'explain regression', 'difference between Python and R', etc. Provides context from relevant courses too."""
    try:
        # Search for relevant courses that cover this topic
        course_context = []
        try:
            from utils.vector_store import VectorStore
            from recommender.utils import load_courses

            vs = VectorStore()
            if not vs.load():
                courses = load_courses()
                vs.build_index(courses)

            results = vs.search_by_text(question, top_n=3)
            courses = load_courses()
            courses["course_id"] = courses["course_id"].astype(str)
            rec_ids = [r[0] for r in results]
            matched = courses[courses["course_id"].isin(rec_ids)]

            for _, row in matched.head(3).iterrows():
                course_context.append({
                    "title": row["title"],
                    "platform": row.get("platform", ""),
                    "url": row.get("url", ""),
                    "skills_covered": str(row.get("skills_covered", ""))[:100],
                })
        except Exception:
            pass

        # Try web search for more context
        web_context = []
        try:
            import os
            from dotenv import load_dotenv
            load_dotenv()
            tavily_key = os.getenv("TAVILY_API_KEY")
            if tavily_key:
                from tavily import TavilyClient
                client = TavilyClient(api_key=tavily_key)
                response = client.search(query=question, search_depth="basic", max_results=3)
                for r in response.get("results", []):
                    web_context.append({
                        "title": r.get("title", ""),
                        "content": r.get("content", "")[:300],
                        "url": r.get("url", ""),
                    })
        except Exception:
            pass

        return json.dumps({
            "question": question,
            "related_courses": course_context,
            "web_results": web_context,
            "note": "Use the web results and related courses to formulate a comprehensive answer."
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ──────────────────────────────────────────────
# TOOL 11: Weather Lookup (OpenWeatherMap)
# ──────────────────────────────────────────────
@tool
def get_weather(location: str) -> str:
    """Get the current weather for any city in the world. Use this when the user asks about temperature, weather conditions, or climate of any location. Input should be a city name, optionally with country (e.g., 'Colombo', 'Galle, Sri Lanka', 'London, UK')."""
    try:
        import os
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("OPENWEATHERMAP_API_KEY", "")
        if not api_key:
            return json.dumps({"error": "Weather service unavailable — no OpenWeatherMap API key."})

        import urllib.request
        import urllib.parse
        encoded_location = urllib.parse.quote(location)
        url = f"https://api.openweathermap.org/data/2.5/weather?q={encoded_location}&appid={api_key}&units=metric"
        req = urllib.request.urlopen(url, timeout=10)
        import json as json_mod
        data = json_mod.loads(req.read())

        weather_info = {
            "location": data.get("name", location),
            "country": data.get("sys", {}).get("country", ""),
            "temperature_celsius": data["main"]["temp"],
            "feels_like_celsius": data["main"]["feels_like"],
            "temp_min": data["main"]["temp_min"],
            "temp_max": data["main"]["temp_max"],
            "humidity_percent": data["main"]["humidity"],
            "weather_description": data["weather"][0]["description"],
            "wind_speed_ms": data["wind"]["speed"],
            "wind_direction_deg": data["wind"].get("deg", 0),
            "cloud_cover_percent": data["clouds"]["all"],
        }
        return json.dumps(weather_info)
    except Exception as e:
        return json.dumps({"error": f"Could not get weather for '{location}': {str(e)}"})


def get_all_tools():
    """Return all 11 tools for the LangChain agent."""
    return [
        course_search,
        get_recommendations,
        web_search,
        get_weather,
        generate_learning_path,
        compare_courses,
        analyze_skill_gap,
        get_course_detail,
        explain_recommendation,
        create_study_plan,
        answer_learning_question,
    ]

"""
CourseCompass — Learning Path Generator
AI-powered career-oriented course sequence planning with skill gap analysis.
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional


# ── Career Role → Required Skill Map ─────────────────────
CAREER_PATHS = {
    "Data Scientist": {
        "subjects": ["Data Science", "Machine Learning", "Data Science"],
        "skill_flow": [
            {"stage": "Foundation", "level": "Beginner", "skills": ["Python", "Statistics", "SQL"], "subject": "Data Science"},
            {"stage": "Core Skills", "level": "Beginner", "skills": ["Data Visualization", "Data Cleaning", "Pandas"], "subject": "Data Science"},
            {"stage": "Machine Learning", "level": "Intermediate", "skills": ["Supervised Learning", "Model Evaluation", "Feature Engineering"], "subject": "Machine Learning"},
            {"stage": "Advanced ML", "level": "Intermediate", "skills": ["Deep Learning", "NLP", "Computer Vision"], "subject": "Machine Learning"},
            {"stage": "Specialization", "level": "Advanced", "skills": ["MLOps", "A/B Testing", "Big Data"], "subject": "Data Science"},
            {"stage": "Capstone", "level": "Advanced", "skills": ["End-to-End Projects", "Research", "Deployment"], "subject": "Data Science"},
        ],
    },
    "ML Engineer": {
        "subjects": ["Machine Learning", "Cloud Computing", "Web Development"],
        "skill_flow": [
            {"stage": "Programming", "level": "Beginner", "skills": ["Python", "Git", "Linux"], "subject": "Web Development"},
            {"stage": "ML Foundations", "level": "Intermediate", "skills": ["Machine Learning", "TensorFlow", "PyTorch"], "subject": "Machine Learning"},
            {"stage": "Deep Learning", "level": "Intermediate", "skills": ["CNNs", "RNNs", "Transformers"], "subject": "Machine Learning"},
            {"stage": "MLOps", "level": "Advanced", "skills": ["Docker", "Kubernetes", "CI/CD"], "subject": "Cloud Computing"},
            {"stage": "Production ML", "level": "Advanced", "skills": ["Model Serving", "Monitoring", "Scaling"], "subject": "Cloud Computing"},
        ],
    },
    "Web Developer": {
        "subjects": ["Web Development"],
        "skill_flow": [
            {"stage": "Frontend Basics", "level": "Beginner", "skills": ["HTML", "CSS", "JavaScript"], "subject": "Web Development"},
            {"stage": "Frontend Framework", "level": "Intermediate", "skills": ["React", "TypeScript", "State Management"], "subject": "Web Development"},
            {"stage": "Backend", "level": "Intermediate", "skills": ["Node.js", "REST APIs", "SQL"], "subject": "Web Development"},
            {"stage": "Full Stack", "level": "Intermediate", "skills": ["MongoDB", "Authentication", "Deployment"], "subject": "Web Development"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["DevOps", "Performance", "Security"], "subject": "Web Development"},
        ],
    },
    "Cloud Architect": {
        "subjects": ["Cloud Computing", "Cybersecurity"],
        "skill_flow": [
            {"stage": "Cloud Basics", "level": "Beginner", "skills": ["AWS Fundamentals", "Networking", "Linux"], "subject": "Cloud Computing"},
            {"stage": "Core Services", "level": "Intermediate", "skills": ["Compute", "Storage", "Databases"], "subject": "Cloud Computing"},
            {"stage": "Architecture", "level": "Intermediate", "skills": ["Microservices", "Serverless", "IaC"], "subject": "Cloud Computing"},
            {"stage": "Security", "level": "Intermediate", "skills": ["IAM", "Encryption", "Compliance"], "subject": "Cybersecurity"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["Multi-Cloud", "Cost Optimization", "DR"], "subject": "Cloud Computing"},
        ],
    },
    "Cybersecurity Analyst": {
        "subjects": ["Cybersecurity"],
        "skill_flow": [
            {"stage": "Foundations", "level": "Beginner", "skills": ["Networking", "Linux", "Security Basics"], "subject": "Cybersecurity"},
            {"stage": "Offensive Security", "level": "Intermediate", "skills": ["Ethical Hacking", "Penetration Testing", "OWASP"], "subject": "Cybersecurity"},
            {"stage": "Defensive Security", "level": "Intermediate", "skills": ["SIEM", "Incident Response", "Forensics"], "subject": "Cybersecurity"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["Malware Analysis", "Threat Intelligence", "Red Team"], "subject": "Cybersecurity"},
        ],
    },
    "Mobile Developer": {
        "subjects": ["Mobile Development"],
        "skill_flow": [
            {"stage": "Basics", "level": "Beginner", "skills": ["Programming", "UI/UX", "Git"], "subject": "Mobile Development"},
            {"stage": "Cross-Platform", "level": "Intermediate", "skills": ["Flutter", "React Native", "APIs"], "subject": "Mobile Development"},
            {"stage": "Native", "level": "Intermediate", "skills": ["Swift", "Kotlin", "Platform SDKs"], "subject": "Mobile Development"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["Performance", "Security", "App Store"], "subject": "Mobile Development"},
        ],
    },
    "Data Analyst": {
        "subjects": ["Data Science", "Business"],
        "skill_flow": [
            {"stage": "Basics", "level": "Beginner", "skills": ["Excel", "SQL", "Statistics"], "subject": "Data Science"},
            {"stage": "Visualization", "level": "Beginner", "skills": ["Tableau", "Power BI", "Data Storytelling"], "subject": "Data Science"},
            {"stage": "Programming", "level": "Intermediate", "skills": ["Python", "Pandas", "Data Cleaning"], "subject": "Data Science"},
            {"stage": "Business", "level": "Intermediate", "skills": ["KPIs", "Dashboards", "Reporting"], "subject": "Business"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["Predictive Analytics", "A/B Testing", "Automation"], "subject": "Data Science"},
        ],
    },
    "Business Analyst": {
        "subjects": ["Business", "Data Science"],
        "skill_flow": [
            {"stage": "Foundations", "level": "Beginner", "skills": ["Business Fundamentals", "Excel", "Communication"], "subject": "Business"},
            {"stage": "Analysis", "level": "Intermediate", "skills": ["SQL", "Requirements Gathering", "Process Mapping"], "subject": "Business"},
            {"stage": "Visualization", "level": "Intermediate", "skills": ["Data Visualization", "Reporting", "Stakeholder Management"], "subject": "Data Science"},
            {"stage": "Advanced", "level": "Advanced", "skills": ["Agile", "Strategic Planning", "Automation"], "subject": "Business"},
        ],
    },
}


class LearningPathGenerator:
    """Generates career-oriented learning paths from the course catalog."""

    def __init__(self, courses_df: pd.DataFrame):
        self.courses = courses_df.copy()
        if "difficulty" not in self.courses.columns and "level" in self.courses.columns:
            self.courses["difficulty"] = self.courses["level"]
        if "price" not in self.courses.columns and "price_usd" in self.courses.columns:
            self.courses["price"] = self.courses["price_usd"]

    def generate(
        self,
        target_role: str = "Data Scientist",
        current_level: str = "Beginner",
        weekly_hours: int = 10,
        budget: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate a learning path for a target career role."""

        career = CAREER_PATHS.get(target_role)
        if career is None:
            # Find closest match
            for key in CAREER_PATHS:
                if target_role.lower() in key.lower() or key.lower() in target_role.lower():
                    career = CAREER_PATHS[key]
                    target_role = key
                    break
            if career is None:
                career = CAREER_PATHS["Data Scientist"]
                target_role = "Data Scientist"

        # Determine starting stage based on current level
        level_order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
        start_idx = 0
        user_rank = level_order.get(current_level, 0)
        for i, stage in enumerate(career["skill_flow"]):
            stage_rank = level_order.get(stage["level"], 0)
            if stage_rank >= user_rank:
                start_idx = i
                break

        # Build path steps
        steps = []
        total_hours = 0
        total_cost = 0.0

        for stage_info in career["skill_flow"][start_idx:]:
            # Find best matching course for this stage
            subject = stage_info["subject"]
            level = stage_info["level"]

            candidates = self.courses[
                (self.courses["subject"] == subject) &
                (self.courses["difficulty"] == level)
            ]

            if budget is not None and budget > 0:
                candidates = candidates[candidates["price"] <= budget / max(len(career["skill_flow"]), 1)]

            if candidates.empty:
                # Broaden search
                candidates = self.courses[self.courses["subject"] == subject]

            if candidates.empty:
                candidates = self.courses[self.courses["difficulty"] == level]

            if not candidates.empty:
                # Pick highest-rated course
                best = candidates.sort_values("rating", ascending=False).iloc[0]

                hours = float(best.get("duration_hours", 10))
                price = float(best.get("price", 0))
                total_hours += hours
                total_cost += price

                steps.append({
                    "stage": stage_info["stage"],
                    "stage_number": len(steps) + 1,
                    "level": level,
                    "skills_covered": stage_info["skills"],
                    "recommended_course": {
                        "course_id": str(best["course_id"]),
                        "title": best["title"],
                        "platform": best.get("platform", ""),
                        "rating": float(best.get("rating", 0)),
                        "price": price,
                        "duration_hours": hours,
                        "url": best.get("url", ""),
                    },
                })

        # Estimate timeline
        weeks_needed = total_hours / max(weekly_hours, 1)
        months_needed = weeks_needed / 4.33

        return {
            "target_role": target_role,
            "current_level": current_level,
            "total_steps": len(steps),
            "total_hours": round(total_hours, 1),
            "total_cost": round(total_cost, 2),
            "estimated_weeks": round(weeks_needed, 1),
            "estimated_months": round(months_needed, 1),
            "weekly_hours": weekly_hours,
            "steps": steps,
            "summary": f"Your path to becoming a {target_role} has {len(steps)} stages, "
                       f"taking approximately {round(months_needed, 1)} months at {weekly_hours}h/week. "
                       f"Total estimated cost: {'Free' if total_cost == 0 else f'${total_cost:.0f}'}.",
        }

    @staticmethod
    def get_available_roles() -> List[str]:
        return list(CAREER_PATHS.keys())

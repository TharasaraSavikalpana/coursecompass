"""
CourseCompass — Multi-Signal Content-Based Scoring
Upgraded from simple subject matching to a comprehensive 6-factor scoring model
with skill overlap, duration fit, price sensitivity, and goal alignment.
"""

import pandas as pd
import numpy as np


def calculate_content_score(course, profile):
    """
    Multi-signal content-based recommendation score.
    
    Factors:
      1. Subject match (25%)
      2. Difficulty alignment (20%)
      3. Skill overlap (20%) — jaccard similarity of skills
      4. Goal alignment (15%)
      5. Duration fit (10%) — matches weekly hours availability
      6. Price sensitivity (10%)
    
    Parameters:
        course: dict/Series with course data
        profile: dict with user profile
    
    Returns:
        float: Score between 0 and 1
    """
    score = 0.0

    # ── 1. Subject match (25%) ───────────────────────────
    course_subject = course.get('subject', '')
    preferred_subject = profile.get('preferred_subject', '')
    if course_subject == preferred_subject:
        score += 0.25
    else:
        # Partial credit for related subjects
        related = {
            'Data Science': ['Machine Learning', 'Data Science'],
            'Machine Learning': ['Data Science', 'Machine Learning'],
            'Web Development': ['Mobile Development', 'Web Development'],
            'Cloud Computing': ['Cybersecurity', 'Cloud Computing'],
            'Business': ['Finance', 'Business'],
        }
        related_subjects = related.get(preferred_subject, [])
        if course_subject in related_subjects:
            score += 0.12  # Half credit for related

    # ── 2. Difficulty alignment (20%) ────────────────────
    difficulty_map = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
    course_diff = difficulty_map.get(
        course.get('difficulty', course.get('level', 'Beginner')), 1
    )
    profile_diff = difficulty_map.get(
        profile.get('preferred_level', 'Beginner'), 1
    )
    diff_delta = abs(course_diff - profile_diff)
    if diff_delta == 0:
        score += 0.20  # Perfect match
    elif diff_delta == 1:
        score += 0.12  # One level off (stretch or reinforcement)
    else:
        score += 0.04  # Two levels off

    # ── 3. Skill overlap (20%) ───────────────────────────
    course_skills = course.get('skills_covered', '')
    known_skills = profile.get('known_skills', [])
    if isinstance(course_skills, str) and course_skills:
        course_skill_set = set(s.strip().lower() for s in course_skills.split(',') if s.strip())
        known_skill_set = set(s.strip().lower() for s in known_skills) if known_skills else set()

        if course_skill_set and known_skill_set:
            # Jaccard-like: skills in course that complement user's known skills
            # We WANT courses that teach skills the user DOESN'T have
            new_skills = course_skill_set - known_skill_set
            skill_score = len(new_skills) / max(len(course_skill_set), 1)
            score += skill_score * 0.20
        else:
            score += 0.10  # Default when no skill data
    else:
        score += 0.10  # Default

    # ── 4. Goal alignment (15%) ──────────────────────────
    goal = profile.get('primary_goal', '')
    price = float(course.get('price', course.get('price_usd', 0)))
    difficulty = course.get('difficulty', course.get('level', 'Beginner'))

    if goal == 'Career change':
        # Career changers value certified, comprehensive courses
        if price > 0:
            score += 0.10  # Willing to invest
        if difficulty in ('Intermediate', 'Advanced'):
            score += 0.05
    elif goal == 'Personal interest':
        # Personal interest → prefer accessible, beginner-friendly
        if difficulty == 'Beginner':
            score += 0.12
        elif price == 0:
            score += 0.08
        else:
            score += 0.05
    elif goal == 'Skill upgrade':
        # Skill upgrade → prefer intermediate+
        if difficulty in ('Intermediate', 'Advanced'):
            score += 0.12
        else:
            score += 0.06
    elif goal == 'Exam preparation':
        score += 0.10
    else:
        score += 0.07

    # ── 5. Duration fit (10%) ────────────────────────────
    weekly_hours = float(profile.get('weekly_hours', 5))
    monthly_hours = weekly_hours * 4.33
    duration = float(course.get('duration_hours', 10))

    if duration <= 0:
        score += 0.05
    elif monthly_hours >= duration:
        score += 0.10  # Can complete in a month — great fit
    elif monthly_hours * 3 >= duration:
        score += 0.07  # Can complete in 3 months
    else:
        score += 0.03  # Will take a long time

    # ── 6. Price sensitivity (10%) ───────────────────────
    budget = profile.get('budget_preference', 'any')
    if budget == 'free' and price == 0:
        score += 0.10
    elif budget == 'free' and price > 0:
        score += 0.02
    elif price == 0:
        score += 0.08  # Free is always good
    elif price <= 50:
        score += 0.07
    elif price <= 100:
        score += 0.05
    else:
        score += 0.03

    # ── Bonus: High rating boost ─────────────────────────
    rating = float(course.get('rating', 0))
    if rating >= 4.5:
        score += 0.05
    elif rating >= 4.0:
        score += 0.02

    return min(score, 1.0)


def get_content_recommendations(courses_df, profile, top_n=6):
    """
    Get content-based recommendations using multi-signal scoring.
    """
    recommendations = []

    for _, course in courses_df.iterrows():
        s = calculate_content_score(course, profile)
        recommendations.append({
            "course_id": course["course_id"],
            "title": course["title"],
            "platform": course.get("platform", ""),
            "subject": course.get("subject", ""),
            "difficulty": course.get("difficulty", course.get("level", "")),
            "rating": course.get("rating", 0),
            "price": course.get("price", course.get("price_usd", 0)),
            "duration_hours": course.get("duration_hours", 0),
            "url": course.get("url", ""),
            "content_score": s,
        })

    rec_df = pd.DataFrame(recommendations)
    rec_df = rec_df.sort_values("content_score", ascending=False).head(top_n)
    return rec_df
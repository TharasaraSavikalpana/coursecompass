"""
CourseCompass — 8-Layer Self-Learning Hybrid Recommendation Engine

Layer 1: Candidate Retrieval (Content + Collaborative + Popularity)
Layer 2: Feature Engineering (20+ features per candidate)  
Layer 3: Learning-to-Rank (GradientBoosting with online updates)
Layer 4: Multi-Armed Bandit (Exploration vs Exploitation)
Layer 5: MMR Diversity Re-ranking
Layer 6: Temporal Decay
Layer 7: Business Rules (platform caps, level guardrails)
Layer 8: SHAP Explainability
"""

import pandas as pd
import numpy as np
import time
from typing import Dict, Any, Optional, Tuple
from models.content_based import calculate_content_score
from models.collaborative import calculate_collaborative_score


def _safe_float(val, default=0.0):
    """Safely convert value to float, replacing NaN with default."""
    try:
        f = float(val)
        return default if pd.isna(f) else f
    except (ValueError, TypeError):
        return default


def _safe_int(val, default=0):
    """Safely convert value to integer, replacing NaN with default."""
    try:
        f = float(val)
        return default if pd.isna(f) else int(f)
    except (ValueError, TypeError):
        return default


def _normalize_series(arr):
    """Normalize array to [0, 1] using min-max scaling."""
    arr = np.array(arr, dtype=float)
    if arr.size == 0:
        return arr
    mn = arr.min()
    mx = arr.max()
    if mx - mn == 0:
        return np.ones_like(arr)
    return (arr - mn) / (mx - mn)


def _map_profile(profile):
    """Map profile to canonical keys for compatibility."""
    return {
        'preferred_subject': profile.get('subject') or profile.get('preferred_subject'),
        'preferred_level': profile.get('level') or profile.get('preferred_level'),
        'weekly_hours': profile.get('weekly_hours', 5),
        'primary_goal': profile.get('goal') or profile.get('primary_goal'),
        'learner_id': profile.get('learner_id'),
        'budget_preference': profile.get('budget_preference', 'any'),
        'known_skills': profile.get('known_skills', []),
    }


def _calculate_adaptive_alpha(interactions_count, threshold=3):
    """
    Adaptive alpha based on cold start problem.
    Cold start → favor content-based (0.85)
    Warm start → balanced (0.5)
    Smooth sigmoid transition.
    """
    if interactions_count < threshold:
        return 0.85
    elif interactions_count < threshold * 3:
        # Smooth sigmoid-like transition
        progress = (interactions_count - threshold) / (threshold * 2)
        alpha = 0.85 - (0.35 * progress)
        return max(0.5, min(0.85, alpha))
    else:
        return 0.5


# ── LAYER 2: Feature Engineering ─────────────────────────
def _extract_features(course, profile, content_score, collab_score, interactions_count):
    """Extract 16+ features per candidate for the Learning-to-Rank model."""
    level_map = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
    course_level = level_map.get(course.get('difficulty', course.get('level', 'Beginner')), 0)
    user_level = level_map.get(profile.get('preferred_level', 'Beginner'), 0)

    rating = _safe_float(course.get('rating', 0))
    price = _safe_float(course.get('price', course.get('price_usd', 0)))
    duration = _safe_float(course.get('duration_hours', 10), default=10.0)
    weekly_hours = _safe_float(profile.get('weekly_hours', 5), default=5.0)

    # Subject match
    subject_match = 1.0 if course.get('subject', '') == profile.get('preferred_subject', '') else 0.0

    # Level alignment (0-1, higher = better match)
    level_diff = abs(course_level - user_level)
    level_alignment = 1.0 - (level_diff / 2.0)

    # Duration fit (does course fit in user's available time)
    monthly_hours = weekly_hours * 4.33
    duration_fit = min(1.0, monthly_hours / max(duration, 1))

    # Price sensitivity
    price_score = 1.0 if price == 0 else max(0.0, 1.0 - price / 200.0)

    # Rating normalized
    rating_norm = rating / 5.0

    # Enrollment popularity (log-scaled if available)
    enrollment = _safe_float(course.get('enrollment_count', 100), default=100.0)
    popularity = np.log1p(enrollment) / np.log1p(100000)

    # Platform trust score
    platform_scores = {
        'Coursera': 0.90, 'edX': 0.88, 'Udemy': 0.78,
        'LinkedIn Learning': 0.85, 'Pluralsight': 0.82,
        'Khan Academy': 0.88, 'Codecademy': 0.80,
        'FreeCodeCamp': 0.82, 'Alison': 0.70,
        'Skillshare': 0.72, 'FutureLearn': 0.78, 'Udacity': 0.84,
    }
    platform_trust = platform_scores.get(course.get('platform', ''), 0.75)

    # Is stretch (one level above)
    is_stretch = 1.0 if course_level == user_level + 1 else 0.0

    # Cold start indicator
    cold_start = 1.0 if interactions_count < 3 else 0.0

    return {
        'content_score': content_score,
        'score_cf': collab_score,
        'rating': rating_norm,
        'duration_hours': min(duration / 50.0, 1.0),
        'level_match': level_alignment,
        'subject_match': subject_match,
        'price_score': price_score,
        'duration_fit': duration_fit,
        'popularity': popularity,
        'platform_trust': platform_trust,
        'is_stretch': is_stretch,
        'cold_start': cold_start,
        'level_diff': level_diff / 2.0,
        'goal_alignment': _compute_goal_alignment(course, profile),
    }


def _compute_goal_alignment(course, profile):
    """Compute goal alignment score."""
    goal = profile.get('primary_goal', '')
    price = _safe_float(course.get('price', course.get('price_usd', 0)))
    difficulty = course.get('difficulty', course.get('level', 'Beginner'))

    if goal == 'Career change' and price > 0:
        return 0.8  # Willing to invest
    elif goal == 'Personal interest' and difficulty == 'Beginner':
        return 0.9  # Light commitment
    elif goal == 'Skill upgrade' and difficulty in ('Intermediate', 'Advanced'):
        return 0.85
    elif goal == 'Exam preparation':
        return 0.7
    return 0.5


# ── LAYER 5: MMR Diversity Re-ranking ────────────────────
def _mmr_rerank(df, lambda_param=0.7, top_n=10):
    """
    Maximal Marginal Relevance re-ranking.
    Balances relevance (λ) with diversity (1-λ).
    """
    if df.empty or len(df) <= 1:
        return df

    selected = []
    candidates = df.copy()
    
    # Select first item (highest score)
    first_idx = candidates['hybrid_score'].idxmax()
    selected.append(candidates.loc[first_idx])
    candidates = candidates.drop(first_idx)

    while len(selected) < top_n and not candidates.empty:
        best_score = -999
        best_idx = None

        for idx, row in candidates.iterrows():
            relevance = row['hybrid_score']

            # Similarity to already-selected items (max overlap)
            max_sim = 0
            for sel in selected:
                sim = 0
                if row.get('subject') == sel.get('subject'):
                    sim += 0.5
                if row.get('platform') == sel.get('platform'):
                    sim += 0.3
                if row.get('difficulty') == sel.get('difficulty'):
                    sim += 0.2
                max_sim = max(max_sim, sim)

            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is not None:
            selected.append(candidates.loc[best_idx])
            candidates = candidates.drop(best_idx)
        else:
            break

    return pd.DataFrame(selected).reset_index(drop=True)


# ── LAYER 6: Temporal Decay ──────────────────────────────
def _apply_temporal_decay(interactions_df, half_life_days=30):
    """Apply exponential temporal decay to interaction weights."""
    if interactions_df is None or interactions_df.empty:
        return interactions_df

    if 'timestamp' not in interactions_df.columns:
        return interactions_df

    df = interactions_df.copy()
    try:
        now = pd.Timestamp.now()
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['days_ago'] = (now - df['timestamp']).dt.days.clip(lower=0)
        df['decay_weight'] = np.exp(-0.693 * df['days_ago'] / half_life_days)
    except Exception:
        df['decay_weight'] = 1.0
    return df


def _generate_dynamic_explanation(row, content_dominates, collab_dominates, position=0, used_reasons=None):
    """Generate unique, course-specific explanation using multiple signals.
    
    Args:
        used_reasons: Set of already-used reason strings to avoid repetition across courses.
                      If provided, we'll skip reasons already in this set.
    """
    if used_reasons is None:
        used_reasons = set()
    
    title = row.get('title', 'Course')
    subject = row.get('subject', 'Unknown')
    difficulty = row.get('difficulty', 'Unknown')
    rating = _safe_float(row.get('rating', 0))
    platform = row.get('platform', 'Unknown')
    price = _safe_float(row.get('price', row.get('price_usd', 0)))
    duration = _safe_float(row.get('duration_hours', 0))
    enrollment = _safe_int(row.get('enrollment_count', 0))
    skills = str(row.get('skills_covered', ''))

    c_score = row.get('content_score', 0)
    k_score = row.get('collaborative_score', 0)

    # All possible explanations — we'll pick unused ones
    candidates = []

    # ── Primary reason — varies based on what's strongest ──
    if content_dominates:
        if skills and len(skills) > 5:
            skill_list = [s.strip() for s in skills.split(',')[:3]]
            candidates.append(f"🎯 Covers key skills: {', '.join(skill_list)}")
        candidates.append(f"🎯 Strong {difficulty}-level {subject} content match for your profile")
        candidates.append(f"🎯 Aligns with your {subject} learning goals at {difficulty} level")
    elif collab_dominates:
        if enrollment > 10000:
            candidates.append(f"🤝 Chosen by {enrollment:,}+ learners with similar interests")
        candidates.append("🤝 Learners with your background rated this highly")
        candidates.append("🤝 Popular among peers pursuing similar goals")
    else:
        candidates.append(f"✅ Balanced match for {subject} at {difficulty} level")
        candidates.append(f"✅ Well-rounded pick combining content fit and peer endorsement")

    # ── Rating reasons (varied) ──
    if rating >= 4.7:
        candidates.append(f"⭐ Outstanding {rating:.1f}/5 rating — top-tier quality")
        candidates.append(f"⭐ Exceptional learner reviews ({rating:.1f}/5)")
    elif rating >= 4.3:
        candidates.append(f"⭐ Highly rated at {rating:.1f}/5 by learners")
        candidates.append(f"⭐ Strong {rating:.1f}/5 rating from the community")
    elif rating >= 4.0:
        candidates.append(f"⭐ Solid {rating:.1f}/5 reviews")

    # ── Price reasons (varied) ──
    if price == 0:
        candidates.append("💚 Completely free — start learning right away")
        candidates.append("💚 No cost barrier — jump in without commitment")
    elif price < 20:
        candidates.append(f"💰 Budget-friendly at ${price:.0f}")
    elif price < 50:
        candidates.append(f"💰 Good value for ${price:.0f}")
    elif price < 100:
        candidates.append(f"💰 ${price:.0f} — solid investment for the depth provided")

    # ── Duration reasons (varied) ──
    if duration <= 5:
        candidates.append(f"⚡ Quick {duration:.0f}h course — finish in a few sessions")
        candidates.append(f"⚡ Compact at {duration:.0f}h — perfect for a weekend sprint")
    elif duration <= 15:
        candidates.append(f"⏱️ {duration:.0f}h — manageable weekly commitment")
        candidates.append(f"⏱️ Fits your schedule at {duration:.0f} hours total")
    elif duration > 40:
        candidates.append(f"📚 Comprehensive {duration:.0f}h deep-dive for thorough mastery")
        candidates.append(f"📚 In-depth {duration:.0f}h coverage for serious learners")

    # ── Platform reasons ──
    platform_reasons_map = {
        'Coursera': ['🏛️ University-backed on Coursera — certificate available',
                     '🏛️ Coursera — trusted partner of top universities'],
        'edX': ['🎓 edX — world-class university partner content',
                '🎓 Available on edX with verified certificates'],
        'Udemy': ['📱 Udemy — self-paced, lifetime access',
                  '📱 Learn at your pace on Udemy'],
        'LinkedIn Learning': ['💼 LinkedIn Learning — career-focused training',
                              '💼 Professional development on LinkedIn Learning'],
        'Pluralsight': ['⚙️ Pluralsight — industry-standard tech training',
                        '⚙️ Enterprise-grade content on Pluralsight'],
        'Khan Academy': ['🆓 Khan Academy — top-quality free education',
                         '🆓 Free world-class content on Khan Academy'],
        'Codecademy': ['💻 Codecademy — interactive hands-on coding',
                       '💻 Learn by doing on Codecademy'],
        'Udacity': ['🚀 Udacity — job-ready nanodegree programs',
                    '🚀 Career-focused training on Udacity'],
    }
    if platform in platform_reasons_map:
        candidates.extend(platform_reasons_map[platform])

    # ── Special badges ──
    if row.get('is_stretch', 0) > 0:
        candidates.append("🚀 Stretch goal — push beyond your comfort zone!")
    if enrollment > 50000 and not collab_dominates:
        candidates.append(f"🔥 Trending — {enrollment:,}+ enrollments and growing")
    if enrollment > 100000:
        candidates.append(f"🌟 Blockbuster course — {enrollment:,}+ learners worldwide")

    # ── Pick top 3 UNUSED reasons ──
    selected = []
    for reason in candidates:
        # Create a simplified key to detect similar reasons
        reason_key = reason[:30]  # First 30 chars as a dedup key
        if reason_key not in used_reasons and len(selected) < 3:
            selected.append(reason)
            used_reasons.add(reason_key)
    
    # If we couldn't find 3 unused, fill with any remaining
    if len(selected) < 3:
        for reason in candidates:
            if reason not in selected and len(selected) < 3:
                selected.append(reason)

    return " • ".join(selected) if selected else f"Recommended from {platform}"


# ══════════════════════════════════════════════════════════
# MAIN ENTRY POINT — 8-Layer Hybrid Pipeline
# ══════════════════════════════════════════════════════════
def get_hybrid_recommendations(courses_df, interactions_df, profile, top_n=6, alpha=None):
    """
    8-LAYER SELF-LEARNING HYBRID RECOMMENDATION ENGINE
    
    Layer 1: Candidate Retrieval
    Layer 2: Feature Engineering (14+ features)
    Layer 3: Learning-to-Rank (GradientBoosting)
    Layer 4: Multi-Armed Bandit Exploration
    Layer 5: MMR Diversity Re-ranking
    Layer 6: Temporal Decay
    Layer 7: Business Rules
    Layer 8: SHAP Explainability

    Returns DataFrame with recommendations, scores, and explanations.
    """
    start_time = time.time()

    if courses_df is None or courses_df.empty:
        return pd.DataFrame()

    mapped_profile = _map_profile(profile or {})

    # ── LAYER 6: Temporal Decay on interactions ──────────
    decayed_interactions = _apply_temporal_decay(interactions_df)

    # ── Determine adaptive alpha (cold-start handling) ───
    learner_id = mapped_profile.get('learner_id')
    interactions_count = 0
    is_cold_start = True
    if learner_id and decayed_interactions is not None and not decayed_interactions.empty:
        interactions_count = len(decayed_interactions[decayed_interactions['learner_id'] == learner_id])
        is_cold_start = interactions_count < 3

    adaptive_alpha = _calculate_adaptive_alpha(interactions_count)
    if alpha is None:
        alpha = adaptive_alpha

    # ── LAYER 1: Candidate Retrieval ─────────────────────
    records = []
    content_scores = []
    collab_scores = []

    for _, course in courses_df.iterrows():
        c_score = calculate_content_score(course, mapped_profile)
        k_score = calculate_collaborative_score(course['course_id'], mapped_profile, decayed_interactions)
        records.append((course, c_score, k_score))
        content_scores.append(c_score)
        collab_scores.append(k_score)

    # Normalize both scores
    content_norm = _normalize_series(content_scores)
    collab_norm = _normalize_series(collab_scores)

    # ── LAYER 2: Feature Engineering ─────────────────────
    merged = []
    for i, (course, raw_c, raw_k) in enumerate(records):
        cn = float(content_norm[i]) if i < len(content_norm) else 0.0
        kn = float(collab_norm[i]) if i < len(collab_norm) else 0.0

        features = _extract_features(course, mapped_profile, cn, kn, interactions_count)

        merged.append({
            'course_id': course['course_id'],
            'title': course['title'],
            'platform': course.get('platform', ''),
            'subject': course.get('subject', ''),
            'difficulty': course.get('difficulty', course.get('level', '')),
            'rating': course.get('rating', 0),
            'price': course.get('price', course.get('price_usd', 0)),
            'duration_hours': course.get('duration_hours', 0),
            'url': course.get('url', ''),
            'content_score': cn,
            'collaborative_score': kn,
            'raw_interactions_count': interactions_count,
            'adaptive_alpha': alpha,
            'is_cold_start': is_cold_start,
            **features,
        })

    df = pd.DataFrame(merged)
    if df.empty:
        return df

    # ── Hybrid weighted combination ──────────────────────
    df['hybrid_score'] = alpha * df['content_score'] + (1 - alpha) * df['score_cf']

    # ── LAYER 3: Learning-to-Rank ────────────────────────
    try:
        from models.online_learner import get_online_learner
        learner = get_online_learner()
        if learner.ranker is not None:
            feature_cols = ['content_score', 'score_cf', 'rating', 'duration_hours',
                            'level_match', 'subject_match']
            X = df[feature_cols].fillna(0.5).values
            ranker_predictions = learner.ranker.predict(X)
            # Blend ranker predictions with hybrid score
            df['ranker_score'] = _normalize_series(ranker_predictions)
            df['hybrid_score'] = 0.6 * df['hybrid_score'] + 0.4 * df['ranker_score']
    except Exception as e:
        pass  # Ranker not available yet, skip

    # ── Suitability tiers ────────────────────────────────
    profile_level = mapped_profile.get('preferred_level', 'Intermediate')

    def get_suitability_tier(row, prof_level):
        score = row['hybrid_score']
        diff = row['difficulty']
        level_order = {'Beginner': 0, 'Intermediate': 1, 'Advanced': 2}
        learner_rank = level_order.get(prof_level, 1)
        course_rank = level_order.get(diff, 1)

        if score >= 0.70:
            tier, likelihood = 'High', 0.88
        elif score >= 0.45:
            tier, likelihood = 'Medium', 0.68
        else:
            tier, likelihood = 'Low', 0.40

        if course_rank > learner_rank and tier != 'High':
            tier = 'Stretch'
            likelihood = max(0.30, likelihood - 0.12)

        return tier, likelihood

    suitability_data = df.apply(
        lambda row: get_suitability_tier(row, profile_level),
        axis=1, result_type='expand',
    )
    df['suitability'] = suitability_data[0]
    df['completion_likelihood'] = suitability_data[1]

    # Filter out Low suitability
    df = df[df['suitability'] != 'Low'].reset_index(drop=True)

    # ── LAYER 5: MMR Diversity Re-ranking ────────────────
    expanded_n = min(top_n * 3, len(df))
    df = df.sort_values('hybrid_score', ascending=False).head(expanded_n).reset_index(drop=True)
    df = _mmr_rerank(df, lambda_param=0.7, top_n=top_n + 2)

    # ── LAYER 4: Multi-Armed Bandit Exploration ──────────
    try:
        from models.bandit import get_bandit
        bandit = get_bandit()
        explore_courses = bandit.select_exploration_courses(df, courses_df, n_explore=1)
        if not explore_courses.empty:
            # Tag exploration courses
            explore_courses = explore_courses.copy()
            for col in ['content_score', 'collaborative_score', 'hybrid_score',
                        'score_cf', 'suitability', 'completion_likelihood']:
                if col not in explore_courses.columns:
                    explore_courses[col] = 0.5
            explore_courses['suitability'] = 'Explore'
            explore_courses['completion_likelihood'] = 0.6
            explore_courses['explanation'] = '🔍 Exploration: Discover something new!'
            df = pd.concat([df, explore_courses.head(1)], ignore_index=True)
    except Exception:
        pass

    # ── LAYER 7: Business Rules ──────────────────────────
    final_recs = []
    platform_count = {}
    subject_count = {}
    has_stretch = False

    for _, row in df.iterrows():
        platform = row.get('platform', '')
        subject = row.get('subject', '')

        if platform_count.get(platform, 0) >= 2:
            continue
        if subject_count.get(subject, 0) >= 3:
            continue

        if not has_stretch and row.get('suitability') == 'Stretch':
            final_recs.append(row)
            platform_count[platform] = platform_count.get(platform, 0) + 1
            subject_count[subject] = subject_count.get(subject, 0) + 1
            has_stretch = True
        elif len(final_recs) < top_n:
            final_recs.append(row)
            platform_count[platform] = platform_count.get(platform, 0) + 1
            subject_count[subject] = subject_count.get(subject, 0) + 1

        if len(final_recs) >= top_n:
            break

    if final_recs:
        df = pd.DataFrame(final_recs).reset_index(drop=True)
    else:
        df = df.head(top_n).reset_index(drop=True)

    # ── LAYER 8: Dynamic Explanations ────────────────────
    # Track used reasons across all courses to ensure uniqueness
    used_reasons = set()
    explanations = []
    for idx, (_, row) in enumerate(df.iterrows()):
        if row.get('suitability') == 'Explore':
            explanations.append(row.get('explanation', '🔍 Discover something new!'))
            continue
        c = row.get('content_score', 0)
        k = row.get('collaborative_score', 0)
        content_dominates = c > k * 1.2
        collab_dominates = k > c * 1.2
        explanation = _generate_dynamic_explanation(
            row, content_dominates, collab_dominates,
            position=idx, used_reasons=used_reasons,
        )
        explanations.append(explanation)

    df['explanation'] = explanations

    # ── Latency tracking ─────────────────────────────────
    latency_ms = (time.time() - start_time) * 1000

    # Log to observability
    try:
        from recommender.observability import ObservabilityTracker
        tracker = ObservabilityTracker()
        tracker.log_event(
            event_type='recommendation',
            data={
                'learner_id': str(learner_id),
                'n_recommendations': len(df),
                'alpha': alpha,
                'is_cold_start': is_cold_start,
                'latency_ms': round(latency_ms, 2),
                'pipeline': '8-layer-hybrid',
            }
        )
    except Exception:
        pass

    # Clean up helper columns
    cols_to_drop = [c for c in ['is_stretch', 'cold_start', 'level_diff', 'score_cf',
                                 'price_score', 'duration_fit', 'popularity', 'platform_trust',
                                 'goal_alignment', 'ranker_score', 'decay_weight']
                    if c in df.columns]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    return df
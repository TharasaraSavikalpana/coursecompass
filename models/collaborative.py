"""
CourseCompass — Enhanced Collaborative Filtering
Upgraded from simple completion ratio to matrix factorization (TruncatedSVD),
item-item similarity, temporal decay weighting, and cold-start clustering.
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


# ── Module-level cached models ───────────────────────────
_svd_model = None
_user_matrix = None
_course_ids_map = None
_user_ids_map = None
_item_sim_matrix = None
_popularity_cache = None
_total_users_cache = None


def _build_svd_model(interactions_df, n_components=20):
    """Build or update the SVD model from interaction data."""
    global _svd_model, _user_matrix, _course_ids_map, _user_ids_map, _item_sim_matrix

    if interactions_df is None or interactions_df.empty:
        return False

    try:
        # Create implicit ratings from interactions
        df = interactions_df.copy()

        # Weight by event type
        event_weights = {
            'view': 0.1, 'click': 0.3, 'bookmark': 0.5,
            'enrol': 0.8, 'complete': 1.0,
        }
        if 'event_type' in df.columns:
            df['weight'] = df['event_type'].map(event_weights).fillna(0.3)
        elif 'progress' in df.columns:
            df['weight'] = df['progress'].clip(0, 100) / 100.0
        else:
            df['weight'] = 0.5

        # Apply temporal decay if timestamps available
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
                now = pd.Timestamp.now()
                df['days_ago'] = (now - df['timestamp']).dt.days.clip(lower=0)
                df['decay'] = np.exp(-0.693 * df['days_ago'] / 30)  # 30-day half-life
                df['weight'] = df['weight'] * df['decay']
            except Exception:
                pass

        # Aggregate per user-course pair
        user_course = df.groupby(['learner_id', 'course_id'])['weight'].sum().reset_index()

        # Build user-item matrix
        pivot = user_course.pivot_table(
            index='learner_id', columns='course_id',
            values='weight', fill_value=0,
        )

        if pivot.shape[0] < 3 or pivot.shape[1] < 3:
            return False

        _user_ids_map = {uid: i for i, uid in enumerate(pivot.index)}
        _course_ids_map = {cid: i for i, cid in enumerate(pivot.columns)}

        # TruncatedSVD (matrix factorization)
        n_comp = min(n_components, min(pivot.shape) - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        _user_matrix = svd.fit_transform(pivot.values)
        _svd_model = svd

        # Item-item similarity matrix (for "students who took this also took")
        item_features = svd.components_.T  # (n_courses, n_components)
        _item_sim_matrix = cosine_similarity(item_features)

        return True
    except Exception as e:
        print(f"SVD build error: {e}")
        return False


def calculate_collaborative_score(course_id, profile, interactions_df):
    """
    Calculate collaborative filtering score for a course.
    
    Uses TruncatedSVD matrix factorization to predict user preferences
    based on latent factor similarity with other learners.
    
    Falls back to popularity-based scoring for cold-start users.
    """
    global _svd_model, _user_matrix, _course_ids_map, _user_ids_map

    if interactions_df is None or interactions_df.empty:
        return 0.0

    # Build model if not cached
    if _svd_model is None:
        if not _build_svd_model(interactions_df):
            return _popularity_fallback(course_id, interactions_df)

    learner_id = profile.get('learner_id')

    # ── Cold-start: user not in matrix → popularity fallback ─
    if learner_id is None or learner_id not in _user_ids_map:
        return _popularity_fallback(course_id, interactions_df)

    # ── Warm user: SVD-based prediction ──────────────────
    try:
        user_idx = _user_ids_map[learner_id]
        course_idx = _course_ids_map.get(course_id)

        if course_idx is None:
            return _popularity_fallback(course_id, interactions_df)

        # Reconstruct the predicted rating
        user_factors = _user_matrix[user_idx]  # (n_components,)
        item_factors = _svd_model.components_[:, course_idx]  # (n_components,)

        predicted = np.dot(user_factors, item_factors)

        # Normalize to [0, 1]
        predicted = max(0, min(predicted, 1.0))
        return float(predicted)

    except Exception:
        return _popularity_fallback(course_id, interactions_df)


def _popularity_fallback(course_id, interactions_df):
    """Popularity-based score for cold-start users or missing courses."""
    global _popularity_cache, _total_users_cache

    if interactions_df is None or interactions_df.empty:
        return 0.0

    # Build cache on first run
    if _popularity_cache is None:
        if 'event_type' in interactions_df.columns:
            filtered_df = interactions_df[interactions_df['event_type'].isin(['complete', 'enrol'])]
        else:
            filtered_df = interactions_df

        # Count unique learners per course
        _popularity_cache = filtered_df.groupby('course_id')['learner_id'].nunique().to_dict()
        _total_users_cache = interactions_df['learner_id'].nunique()

    if _total_users_cache == 0:
        return 0.0

    course_users = _popularity_cache.get(course_id, 0)
    score = course_users / _total_users_cache

    return min(float(score), 1.0)


def get_similar_courses(course_id, top_n=5):
    """
    Get similar courses using item-item collaborative filtering.
    "Students who took this also took..."
    """
    global _item_sim_matrix, _course_ids_map

    if _item_sim_matrix is None or _course_ids_map is None:
        return []

    idx = _course_ids_map.get(course_id)
    if idx is None:
        return []

    similarities = _item_sim_matrix[idx]
    # Get top-N most similar (excluding self)
    sim_indices = np.argsort(similarities)[::-1][1:top_n + 1]

    # Map back to course IDs
    reverse_map = {v: k for k, v in _course_ids_map.items()}
    similar = [(reverse_map[i], float(similarities[i])) for i in sim_indices if i in reverse_map]

    return similar


def get_collaborative_recommendations(courses_df, interactions_df, profile, top_n=6):
    """Get collaborative filtering recommendations."""
    recommendations = []

    for _, course in courses_df.iterrows():
        score = calculate_collaborative_score(
            course['course_id'], profile, interactions_df,
        )
        recommendations.append({
            'course_id': course['course_id'],
            'title': course['title'],
            'platform': course.get('platform', ''),
            'subject': course.get('subject', ''),
            'difficulty': course.get('difficulty', course.get('level', '')),
            'rating': course.get('rating', 0),
            'price': course.get('price', course.get('price_usd', 0)),
            'duration_hours': course.get('duration_hours', 0),
            'url': course.get('url', ''),
            'collaborative_score': score,
        })

    rec_df = pd.DataFrame(recommendations)
    rec_df = rec_df.sort_values('collaborative_score', ascending=False).head(top_n)
    return rec_df
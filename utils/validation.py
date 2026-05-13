"""
IMPROVEMENT 8: Performance and robustness safeguards.

Handles edge cases gracefully:
- Empty datasets
- Missing learner_id
- Missing courses
- Invalid recommendations
"""

import pandas as pd
import streamlit as st
from typing import Tuple, Optional


class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


def validate_courses_data(courses_df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
    """
    IMPROVEMENT 8: Validate courses dataset.
    
    Returns:
        (is_valid, error_message)
    """
    if courses_df is None:
        return False, "Courses dataset is None"
    
    if courses_df.empty:
        return False, "Courses dataset is empty"
    
    required_cols = ['course_id', 'title', 'subject', 'difficulty']
    missing = [c for c in required_cols if c not in courses_df.columns]
    
    if missing:
        return False, f"Missing required columns: {', '.join(missing)}"
    
    return True, None


def validate_interactions_data(interactions_df: Optional[pd.DataFrame]) -> Tuple[bool, Optional[str]]:
    """Validate interactions dataset (may be empty for new users)."""
    if interactions_df is None or interactions_df.empty:
        return True, None  # Empty interactions is OK
    
    required_cols = ['learner_id', 'course_id']
    missing = [c for c in required_cols if c not in interactions_df.columns]
    
    if missing:
        return False, f"Missing required columns in interactions: {', '.join(missing)}"
    
    return True, None


def validate_profile(profile: dict) -> Tuple[bool, Optional[str]]:
    """Validate learner profile."""
    if not profile:
        return False, "Profile is empty"
    
    required_keys = ['preferred_subject', 'preferred_level']
    missing = [k for k in required_keys if k not in profile or not profile[k]]
    
    if missing:
        return False, f"Missing profile fields: {', '.join(missing)}"
    
    valid_levels = ['Beginner', 'Intermediate', 'Advanced']
    if profile.get('preferred_level') not in valid_levels:
        return False, f"Invalid skill level. Must be one of: {', '.join(valid_levels)}"
    
    return True, None


def safe_get_learner_interaction_count(
    learner_id: Optional[str],
    interactions_df: Optional[pd.DataFrame]
) -> int:
    """
    IMPROVEMENT 8: Safely get interaction count for learner.
    Handles missing learner_id and empty interactions.
    """
    if not learner_id or interactions_df is None or interactions_df.empty:
        return 0
    
    try:
        count = len(interactions_df[interactions_df['learner_id'] == learner_id])
        return max(0, count)
    except (KeyError, TypeError, AttributeError):
        return 0


def validate_recommendations(recommendations_df: Optional[pd.DataFrame]) -> Tuple[bool, Optional[str]]:
    """
    IMPROVEMENT 8: Validate recommendation output.
    Ensures no invalid scores or missing essential fields.
    """
    if recommendations_df is None:
        return False, "Recommendations are None"
    
    if recommendations_df.empty:
        return True, None  # Empty recs is OK (just means no match)
    
    required_cols = ['course_id', 'title', 'hybrid_score']
    missing = [c for c in required_cols if c not in recommendations_df.columns]
    
    if missing:
        return False, f"Missing required columns in recommendations: {', '.join(missing)}"
    
    # Check for invalid scores
    if (recommendations_df['hybrid_score'] < 0).any() or (recommendations_df['hybrid_score'] > 1).any():
        return False, "Hybrid scores must be between 0 and 1"
    
    return True, None


def safe_get_recommendations(
    courses_df: pd.DataFrame,
    interactions_df: Optional[pd.DataFrame],
    profile: dict,
    get_hybrid_fn,
    top_n: int = 10
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Wrapper for safe recommendation generation using hybrid model.
    
    Returns:
        (recommendations_df, error_message)
        If error_message is not None, recommendations_df may be empty DataFrame
    """
    # Validate inputs
    valid, error = validate_courses_data(courses_df)
    if not valid:
        return pd.DataFrame(), error
    
    valid, error = validate_interactions_data(interactions_df)
    if not valid:
        return pd.DataFrame(), error
    
    valid, error = validate_profile(profile)
    if not valid:
        return pd.DataFrame(), error
    
    try:
        recommendations = get_hybrid_fn(
            courses_df,
            interactions_df,
            profile,
            top_n=top_n
        )
        
        # Validate output
        valid, error = validate_recommendations(recommendations)
        if not valid:
            return pd.DataFrame(), error
        
        return recommendations, None
        
    except Exception as e:
        return pd.DataFrame(), f"Error generating recommendations: {str(e)}"


def show_error_with_suggestions(error_message: str):
    """Display error message with helpful suggestions."""
    st.error(f"❌ **Error**: {error_message}")
    
    st.markdown("**Suggestions:**")
    st.markdown("""
    - Check that your profile is set up correctly
    - Try using a different subject or skill level
    - Ensure data files exist in `data/raw/`
    - Refresh the page and try again
    """)

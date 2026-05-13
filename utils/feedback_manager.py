"""
IMPROVEMENT 6: Feedback loop system.

Stores user feedback (Like/Not interested) for future system learning.
Simple CSV-based storage shows adaptability potential.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
import streamlit as st


FEEDBACK_FILE = "data/processed/feedback.csv"


def _ensure_feedback_file():
    """Create feedback CSV if it doesn't exist."""
    Path(FEEDBACK_FILE).parent.mkdir(parents=True, exist_ok=True)
    
    if not Path(FEEDBACK_FILE).exists():
        df = pd.DataFrame(columns=[
            'timestamp', 'learner_id', 'course_id', 'course_title', 
            'feedback_type', 'session_id'
        ])
        df.to_csv(FEEDBACK_FILE, index=False)


def store_feedback(course_id, course_title, feedback_type, learner_id=None, session_id=None):
    """
    Store user feedback.
    
    Args:
        course_id (str): Course ID
        course_title (str): Course title for readability
        feedback_type (str): 'like' or 'not_interested'
        learner_id (str, optional): User ID
        session_id (str, optional): Session identifier
    """
    _ensure_feedback_file()
    
    new_feedback = {
        'timestamp': datetime.now().isoformat(),
        'learner_id': learner_id or 'anonymous',
        'course_id': course_id,
        'course_title': course_title,
        'feedback_type': feedback_type,
        'session_id': session_id or 'unknown'
    }
    
    df = pd.read_csv(FEEDBACK_FILE)
    df = pd.concat([df, pd.DataFrame([new_feedback])], ignore_index=True)
    df.to_csv(FEEDBACK_FILE, index=False)
    
    return True


def get_feedback_summary():
    """Get summary of feedback collected."""
    _ensure_feedback_file()
    
    if not Path(FEEDBACK_FILE).exists() or Path(FEEDBACK_FILE).stat().st_size == 0:
        return {
            'total_feedback': 0,
            'likes': 0,
            'not_interested': 0,
            'most_liked_courses': pd.DataFrame(),
            'most_disliked_courses': pd.DataFrame()
        }
    
    df = pd.read_csv(FEEDBACK_FILE)
    
    if df.empty:
        return {
            'total_feedback': 0,
            'likes': 0,
            'not_interested': 0,
            'most_liked_courses': pd.DataFrame(),
            'most_disliked_courses': pd.DataFrame()
        }
    
    total = len(df)
    likes = len(df[df['feedback_type'] == 'like'])
    not_interested = len(df[df['feedback_type'] == 'not_interested'])
    
    most_liked = df[df['feedback_type'] == 'like']['course_title'].value_counts().head(5)
    most_disliked = df[df['feedback_type'] == 'not_interested']['course_title'].value_counts().head(5)
    
    return {
        'total_feedback': total,
        'likes': likes,
        'not_interested': not_interested,
        'like_ratio': (likes / total * 100) if total > 0 else 0,
        'most_liked_courses': most_liked,
        'most_disliked_courses': most_disliked,
    }

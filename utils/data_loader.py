"""
CourseCompass — Data Loader v2.0
Loads courses, learners, and interactions CSVs with column normalization
for compatibility between the old and new dataset schemas.
"""

import pandas as pd
import streamlit as st
from pathlib import Path


@st.cache_data
def load_courses():
    """Load courses data from CSV with column normalization."""
    try:
        df = pd.read_csv('data/raw/courses.csv')

        # Normalize column names for internal use
        rename_map = {}
        if 'level' in df.columns and 'difficulty' not in df.columns:
            rename_map['level'] = 'difficulty'
        if 'price_usd' in df.columns and 'price' not in df.columns:
            rename_map['price_usd'] = 'price'
        if rename_map:
            df = df.rename(columns=rename_map)

        # Ensure essential columns exist with defaults
        if 'skills_covered' not in df.columns:
            df['skills_covered'] = ''
        if 'prerequisites' not in df.columns:
            df['prerequisites'] = 'None'
        if 'certification_type' not in df.columns:
            df['certification_type'] = ''
        if 'instructor' not in df.columns:
            df['instructor'] = ''
        if 'enrollment_count' not in df.columns:
            df['enrollment_count'] = 0
        if 'review_count' not in df.columns:
            df['review_count'] = 0
        if 'language' not in df.columns:
            df['language'] = 'English'

        return df

    except FileNotFoundError:
        st.error("courses.csv not found. Please run: python scripts/generate_datasets.py")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading courses.csv: {e}")
        return pd.DataFrame()


@st.cache_data
def load_learners():
    """Load learners data from CSV with column normalization."""
    try:
        df = pd.read_csv('data/raw/learners.csv')

        # Ensure new columns exist
        if 'learning_style' not in df.columns:
            df['learning_style'] = 'Mixed'
        if 'budget_preference' not in df.columns:
            df['budget_preference'] = 'any'
        if 'career_stage' not in df.columns:
            df['career_stage'] = ''
        if 'known_skills' not in df.columns:
            df['known_skills'] = ''
        if 'target_role' not in df.columns:
            df['target_role'] = ''

        return df

    except FileNotFoundError:
        st.warning("learners.csv not found.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading learners.csv: {e}")
        return pd.DataFrame()


@st.cache_data
def load_interactions():
    """Load interactions data from CSV."""
    try:
        df = pd.read_csv('data/raw/interactions.csv')

        # Ensure session_duration column exists
        if 'session_duration' not in df.columns:
            df['session_duration'] = 0

        return df

    except FileNotFoundError:
        st.warning("interactions.csv not found.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading interactions.csv: {e}")
        return pd.DataFrame()


def get_all_data():
    """Load all datasets."""
    courses = load_courses()
    learners = load_learners()
    interactions = load_interactions()
    return courses, learners, interactions


def get_dataset_stats():
    """Get summary statistics of all datasets."""
    courses = load_courses()
    learners = load_learners()
    interactions = load_interactions()

    return {
        'total_courses': len(courses),
        'total_learners': len(learners),
        'total_interactions': len(interactions),
        'platforms': courses['platform'].nunique() if not courses.empty else 0,
        'subjects': courses['difficulty'].nunique() if not courses.empty else 0,
        'free_courses': int((courses['price'] == 0).sum()) if not courses.empty else 0,
        'countries': learners['country'].nunique() if not learners.empty else 0,
        'active_learners': interactions['learner_id'].nunique() if not interactions.empty else 0,
    }
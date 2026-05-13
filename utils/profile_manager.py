"""
Profile Manager - Handles saving and loading user profiles permanently
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
import streamlit as st
import json

PROFILES_FILE = "data/processed/user_profiles.csv"


def _ensure_profiles_file():
    """Create profiles CSV if it doesn't exist."""
    Path(PROFILES_FILE).parent.mkdir(parents=True, exist_ok=True)
    
    if not Path(PROFILES_FILE).exists():
        df = pd.DataFrame(columns=[
            'learner_id', 'subject', 'level', 'weekly_hours', 'goal', 
            'skill_progression', 'created_at', 'updated_at', 'profile_data'
        ])
        df.to_csv(PROFILES_FILE, index=False)


def save_profile(learner_id, profile_data):
    """
    Save a user profile permanently.
    
    Args:
        learner_id (str): Unique learner identifier
        profile_data (dict): Profile information containing:
            - subject: Preferred subject
            - level: Skill level
            - weekly_hours: Weekly study time
            - goal: Learning goal
            - skill_progression: Progression preference
    
    Returns:
        bool: True if saved successfully
    """
    _ensure_profiles_file()
    
    # Check if profile already exists
    df = pd.read_csv(PROFILES_FILE)
    existing = df[df['learner_id'] == learner_id]
    
    profile_record = {
        'learner_id': learner_id,
        'subject': profile_data.get('subject', profile_data.get('preferred_subject', 'Unknown')),
        'level': profile_data.get('level', profile_data.get('preferred_level', 'Beginner')),
        'weekly_hours': profile_data.get('weekly_hours', 5),
        'goal': profile_data.get('goal', profile_data.get('primary_goal', 'Career change')),
        'skill_progression': profile_data.get('skill_progression', 'Stay at my level'),
        'created_at': existing.iloc[0]['created_at'] if not existing.empty else datetime.now().isoformat(),
        'updated_at': datetime.now().isoformat(),
        'profile_data': json.dumps(profile_data)  # Store full profile as JSON
    }
    
    if not existing.empty:
        # Update existing profile
        df.loc[df['learner_id'] == learner_id] = list(profile_record.values())
    else:
        # Add new profile
        df = pd.concat([df, pd.DataFrame([profile_record])], ignore_index=True)
    
    df.to_csv(PROFILES_FILE, index=False)
    return True


def load_profile(learner_id):
    """
    Load a user profile by learner_id.
    
    Args:
        learner_id (str): Unique learner identifier
    
    Returns:
        dict: Profile data or None if not found
    """
    _ensure_profiles_file()
    
    df = pd.read_csv(PROFILES_FILE)
    
    if df.empty:
        return None
    
    profile_row = df[df['learner_id'] == learner_id]
    
    if profile_row.empty:
        return None
    
    row = profile_row.iloc[0]
    
    # Try to parse JSON profile data first, fall back to individual columns
    try:
        profile_data = json.loads(row['profile_data'])
    except:
        profile_data = {
            'subject': row['subject'],
            'level': row['level'],
            'weekly_hours': row['weekly_hours'],
            'goal': row['goal'],
            'skill_progression': row['skill_progression'],
            'preferred_subject': row['subject'],
            'preferred_level': row['level'],
            'primary_goal': row['goal'],
            'learner_id': learner_id
        }
    
    return profile_data


def get_all_profiles():
    """Get all saved profiles."""
    _ensure_profiles_file()
    
    df = pd.read_csv(PROFILES_FILE)
    return df


def delete_profile(learner_id):
    """Delete a profile by learner_id."""
    _ensure_profiles_file()
    
    df = pd.read_csv(PROFILES_FILE)
    df = df[df['learner_id'] != learner_id]
    df.to_csv(PROFILES_FILE, index=False)
    return True


def profile_exists(learner_id):
    """Check if a profile exists."""
    _ensure_profiles_file()
    
    df = pd.read_csv(PROFILES_FILE)
    return not df[df['learner_id'] == learner_id].empty


def get_profile_count():
    """Get number of saved profiles."""
    _ensure_profiles_file()
    
    df = pd.read_csv(PROFILES_FILE)
    return len(df)

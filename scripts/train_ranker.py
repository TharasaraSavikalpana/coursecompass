import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.getcwd())

from models.course_ranker import CourseRanker

def train_ranker():
    print("Loading data for training...")
    interactions = pd.read_csv('data/raw/interactions.csv')
    courses = pd.read_csv('data/raw/courses.csv')
    learners = pd.read_csv('data/raw/learners.csv')
    
    # Merge to get full feature set
    df = interactions.merge(courses, on='course_id', suffixes=('_interaction', '_course'))
    df = df.merge(learners, on='learner_id', suffixes=('', '_learner'))
    
    # Map the courses rating to 'rating' for the ranker
    df['rating'] = df['rating_course']
    
    # Feature Engineering for training
    df['level_match'] = (df['level'] == df['preferred_level']).astype(int)
    df['subject_match'] = (df['subject'] == df['preferred_subject']).astype(int)
    
    # Simulate content/cf scores from retrieval stage
    # In a real system, these would be the actually logged scores from retrieval
    # For training, we add some noise to the implicit rating to simulate these
    df['content_score'] = np.clip(df['implicit_rating'] / 5.0 + np.random.normal(0, 0.1, len(df)), 0, 1)
    df['score_cf'] = np.clip(df['implicit_rating'] / 5.0 + np.random.normal(0, 0.2, len(df)), 0, 1)
    
    ranker = CourseRanker()
    # train() uses self.feature_cols = ['content_score', 'score_cf', 'rating', 'duration_hours', 'level_match', 'subject_match']
    ranker.train(df)
    
    print("Ranker training complete!")

if __name__ == "__main__":
    train_ranker()

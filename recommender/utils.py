import functools
import pandas as pd
import os


@functools.lru_cache(maxsize=1)
def load_courses() -> pd.DataFrame:
    """Load courses data, preferring parquet if available, falling back to CSV"""
    parquet_path = "data/processed/courses.parquet"
    csv_path = "data/raw/courses.csv"
    
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"Could not find courses data at {parquet_path} or {csv_path}")


@functools.lru_cache(maxsize=1)
def load_course_features() -> pd.DataFrame:
    """Load course features, preferring parquet if available"""
    parquet_path = "data/processed/course_features.parquet"
    
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    else:
        # Generate features from courses if parquet doesn't exist
        courses = load_courses()
        # This would need to match your feature engineering logic
        return courses


@functools.lru_cache(maxsize=1)
def load_ratings() -> pd.DataFrame:
    """Load ratings data, preferring parquet if available, falling back to interactions CSV"""
    parquet_path = "data/processed/ratings.parquet"
    csv_path = "data/raw/interactions.csv"
    
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    elif os.path.exists(csv_path):
        interactions = pd.read_csv(csv_path)
        # Convert interactions to ratings format if needed
        return interactions
    else:
        raise FileNotFoundError(f"Could not find ratings data at {parquet_path} or {csv_path}")
@functools.lru_cache(maxsize=1)
def load_learners() -> pd.DataFrame:
    """Load learners data from raw CSV"""
    csv_path = "data/raw/learners.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    else:
        raise FileNotFoundError(f"Could not find learners data at {csv_path}")

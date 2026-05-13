import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime
import numpy as np

def seed_database(db_path: str = 'database/coursecompass.db'):
    """Populate the SQL database using existing simulated data as a baseline."""
    
    # 1. Connect to Database
    if not Path(db_path).exists():
        print(f"Error: Database {db_path} does not exist. Run init_db.py first.")
        return
        
    conn = sqlite3.connect(db_path)
    # Enable foreign keys
    conn.execute("PRAGMA foreign_keys = ON;")
    cursor = conn.cursor()
    
    print("Beginning data migration...")
    
    try:
        # 2. SEED CATEGORIES (Dynamic from Courses)
        print("Migrating Categories...")
        try:
            courses_df = pd.read_csv('data/raw/courses.csv')
            unique_categories = courses_df['subject'].unique()
            
            for cat in unique_categories:
                cursor.execute(
                    "INSERT OR IGNORE INTO Categories (CategoryName) VALUES (?)", 
                    (cat,)
                )
            
            # Create a lookup dictionary for swift inserts later
            cursor.execute("SELECT CategoryName, CategoryID FROM Categories")
            cat_map = {row[0]: row[1] for row in cursor.fetchall()}
            
        except FileNotFoundError:
            print("Warning: courses.csv not found. Category seeding skipped.")
            cat_map = {}


        # 3. SEED COURSES
        print("Migrating Courses...")
        if not courses_df.empty and cat_map:
            course_insert_data = []
            for _, row in courses_df.iterrows():
                # Map subjective levels to Enum constraints (Beginner, Intermediate, Advanced)
                level = str(row.get('level', 'Beginner')).strip().title()
                if level not in ['Beginner', 'Intermediate', 'Advanced']:
                    level = 'Intermediate' # Fallback
                
                # Extract numerical duration or provide default
                duration = row.get('duration_hours', 10.0)
                if pd.isna(duration):
                    duration = 10.0
                    
                course_insert_data.append((
                    int(row['course_id']), # Keep original IDs to match interactions
                    str(row['title']),
                    cat_map.get(row['subject'], 1), # Fallback to 1 if missing
                    level,
                    float(duration),
                    f"A comprehensive {row['subject']} course from {row.get('platform', 'Unknown')}."
                ))
            
            try:
                cursor.executemany(
                    """INSERT OR IGNORE INTO Courses 
                       (CourseID, Title, CategoryID, DifficultyLevel, Duration, Description)
                       VALUES (?, ?, ?, ?, ?, ?)""", 
                    course_insert_data
                )
                print(f"Inserted {len(course_insert_data)} courses.")
            except sqlite3.Error as e:
                print(f"Error inserting courses: {e}")


        # 4. SEED USERS (from learners.csv)
        print("Migrating Users...")
        try:
            learners_df = pd.read_csv('data/raw/learners.csv')
            
            user_insert_data = []
            for _, row in learners_df.iterrows():
                level = str(row.get('preferred_level', 'Beginner')).strip().title()
                if level not in ['Beginner', 'Intermediate', 'Advanced']:
                    level = 'Intermediate'
                    
                user_insert_data.append((
                    int(row['learner_id']),
                    f"Learner {row['learner_id']}",
                    f"learner{row['learner_id']}@student.edu",
                    "student_hash_placeholder",
                    "User",
                    level
                ))
            
            try:
                cursor.executemany(
                    """INSERT OR IGNORE INTO Users 
                       (UserID, Name, Email, PasswordHash, Role, SkillLevel)
                       VALUES (?, ?, ?, ?, ?, ?)""", 
                    user_insert_data
                )
                print(f"Inserted {len(user_insert_data)} users.")
            except sqlite3.Error as e:
                print(f"Error inserting users: {e}")
                
        except FileNotFoundError:
            print("Warning: learners.csv not found. User seeding skipped.")


        # 5. SEED ENROLLMENTS & RATINGS (from interactions.csv)
        print("Migrating Enrollments and Ratings...")
        try:
            interactions_df = pd.read_csv('data/raw/interactions.csv')
            
            # Deduplicate enrollments (one user cannot enroll twice concurrently in this schema)
            # We assume any interaction means they "Enrolled"
            enrollments = interactions_df[['learner_id', 'course_id']].drop_duplicates()
            
            enrollment_data = [
                (int(row['learner_id']), int(row['course_id']), 50.0, 'In Progress') 
                for _, row in enrollments.iterrows()
            ]
            
            try:
                cursor.executemany(
                    """INSERT OR IGNORE INTO Enrollments 
                       (UserID, CourseID, ProgressPercentage, CompletionStatus)
                       VALUES (?, ?, ?, ?)""", 
                    enrollment_data
                )
                print(f"Inserted {len(enrollment_data)} enrollments.")
            except sqlite3.Error as e:
                print(f"Error inserting enrollments: {e}")
            
            # Migrate ratings where available
            ratings_df = interactions_df.dropna(subset=['rating'])
            rating_data = []
            for _, row in ratings_df.iterrows():
                rating = float(row['rating'])
                if 1.0 <= rating <= 5.0:
                    rating_data.append((int(row['learner_id']), int(row['course_id']), rating, "Historical feedback"))
            
            try:
                cursor.executemany(
                    """INSERT OR IGNORE INTO Ratings 
                       (UserID, CourseID, RatingValue, FeedbackText)
                       VALUES (?, ?, ?, ?)""", 
                    rating_data
                )
                print(f"Inserted {len(rating_data)} ratings.")
            except sqlite3.Error as e:
                print(f"Error inserting ratings: {e}")
                
        except FileNotFoundError:
            print("Warning: interactions.csv not found. Interaction seeding skipped.")


        # Commit all changes
        conn.commit()
        print("\n✅ Database Seeding Complete!")
        
        # Print summary
        cursor.execute("SELECT COUNT(*) FROM Courses")
        print(f"Total Courses Inserted: {cursor.fetchone()[0]}")
        cursor.execute("SELECT COUNT(*) FROM Users")
        print(f"Total Users Inserted: {cursor.fetchone()[0]}")
        cursor.execute("SELECT COUNT(*) FROM Enrollments")
        print(f"Total Enrollments Inserted: {cursor.fetchone()[0]}")

    except sqlite3.Error as e:
        print(f"SQL Error during seeding: {e}")
        conn.rollback()
    except Exception as e:
        print(f"Unexpected error: {e}")
        conn.rollback()
    finally:
        conn.close()

if __name__ == '__main__':
    seed_database()

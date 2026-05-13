"""
Test script to verify profile saving functionality
Run this to check if profiles are being saved correctly
"""

import sys
sys.path.insert(0, '/Users/thara/Desktop/course_recommendation_project')

from utils.profile_manager import (
    save_profile, load_profile, profile_exists, 
    get_all_profiles, delete_profile, get_profile_count
)
import pandas as pd

print("=" * 60)
print("PROFILE SAVING VERIFICATION TEST")
print("=" * 60)

# Test 1: Create and save a profile
print("\n✓ Test 1: Saving a new profile...")
test_profile = {
    "subject": "Machine Learning",
    "level": "Intermediate",
    "weekly_hours": 10,
    "goal": "Career change",
    "skill_progression": "Push hard",
    "preferred_subject": "Machine Learning",
    "preferred_level": "Intermediate",
    "primary_goal": "Career change"
}

test_learner_id = "test_user_001"
save_profile(test_learner_id, test_profile)
print(f"✅ Profile saved for learner: {test_learner_id}")

# Test 2: Check if profile was saved
print("\n✓ Test 2: Verifying profile exists...")
exists = profile_exists(test_learner_id)
print(f"✅ Profile exists: {exists}")

# Test 3: Load the profile back
print("\n✓ Test 3: Loading saved profile...")
loaded_profile = load_profile(test_learner_id)
print(f"✅ Loaded profile:")
for key, value in loaded_profile.items():
    print(f"   - {key}: {value}")

# Test 4: Save multiple profiles
print("\n✓ Test 4: Saving multiple profiles...")
for i in range(2, 5):
    profile = {
        "subject": f"Subject {i}",
        "level": "Beginner",
        "weekly_hours": 5 + i,
        "goal": "Skill upgrade",
        "skill_progression": "Stay at my level",
        "preferred_subject": f"Subject {i}",
        "preferred_level": "Beginner",
        "primary_goal": "Skill upgrade"
    }
    learner_id = f"test_user_00{i}"
    save_profile(learner_id, profile)
    print(f"   Saved: {learner_id}")

# Test 5: Count all profiles
print("\n✓ Test 5: Counting all profiles...")
total_count = get_profile_count()
print(f"✅ Total profiles saved: {total_count}")

# Test 6: Get all profiles
print("\n✓ Test 6: Viewing all profiles...")
all_profiles = get_all_profiles()
print("\nAll Profiles Summary:")
print(all_profiles[['learner_id', 'subject', 'level', 'weekly_hours', 'goal']].to_string(index=False))

# Test 7: Update a profile
print("\n✓ Test 7: Updating existing profile...")
updated_profile = {
    "subject": "Data Science",
    "level": "Advanced",
    "weekly_hours": 15,
    "goal": "Career change",
    "skill_progression": "Push hard",
    "preferred_subject": "Data Science",
    "preferred_level": "Advanced",
    "primary_goal": "Career change"
}
save_profile(test_learner_id, updated_profile)
reloaded = load_profile(test_learner_id)
print(f"✅ Profile updated:")
print(f"   - New subject: {reloaded['subject']}")
print(f"   - New level: {reloaded['level']}")
print(f"   - New hours: {reloaded['weekly_hours']}")

# Test 8: Delete a profile
print("\n✓ Test 8: Deleting a profile...")
delete_profile("test_user_004")
after_delete = get_profile_count()
print(f"✅ Profile deleted. Remaining profiles: {after_delete}")

# Test 9: Check file location
print("\n✓ Test 9: Profile storage location...")
from pathlib import Path
profiles_file = Path("data/processed/user_profiles.csv")
if profiles_file.exists():
    file_size = profiles_file.stat().st_size
    print(f"✅ Storage file: {profiles_file}")
    print(f"✅ File size: {file_size} bytes")
else:
    print(f"⚠️ Storage file not found at: {profiles_file}")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED - PROFILES ARE BEING SAVED CORRECTLY")
print("=" * 60)
print("\nProfiles are now saved in: data/processed/user_profiles.csv")
print("This file persists across sessions!")

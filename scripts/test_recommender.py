import pandas as pd
from recommender.hybrid import HybridRecommender

def test_hybrid_recommender():
    recommender = HybridRecommender()
    
    # Test for a specific learner and course
    learner_id = "1"
    course_id = "2"
    
    print(f"Testing recommendations for Learner {learner_id} based on Course {course_id}...")
    recs = recommender.recommend(learner_id, course_id, top_n=5)
    
    print("\nRecommendations (Top 5):")
    print(recs)
    
    if "rerank_score" in recs.columns and "final_score" in recs.columns:
        print("\nSuccess: Two-stage ranking columns are present.")
    else:
        print("\nFailure: Missing ranking columns.")

if __name__ == "__main__":
    test_hybrid_recommender()

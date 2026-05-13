import pandas as pd

from .content_based import ContentBasedRecommender
from .collaborative import CollaborativeRecommender
from .utils import load_learners
from .observability import ObservabilityTracker
from models.course_ranker import CourseRanker
import time


class HybridRecommender:
    def __init__(self, alpha_content: float = 0.5, alpha_cf: float = 0.5) -> None:
        self.cb = ContentBasedRecommender()
        self.cf = CollaborativeRecommender()
        self.ranker = CourseRanker()
        self.tracker = ObservabilityTracker()
        self.learners = load_learners()
        self.alpha_content = alpha_content
        self.alpha_cf = alpha_cf

    def recommend(
        self,
        learner_id: str,
        seed_course_id: str,
        top_n: int = 10,
        alpha_content: float | None = None,
        alpha_cf: float | None = None,
    ) -> pd.DataFrame:
        start_time = time.time()
        
        # Dynamic weighting based on interaction history (Cold Start Solution)
        from utils.data_loader import load_interactions
        interactions = load_interactions()
        user_history = len(interactions[interactions['learner_id'].astype(str) == str(learner_id)])
        is_cold_start = user_history < 3
        
        if alpha_content is None and alpha_cf is None:
            if is_cold_start:
                ac, af = 0.8, 0.2  # Rely heavily on profile for new users
            elif user_history < 10:
                ac, af = 0.6, 0.4  # Balance as they interact more
            else:
                ac, af = 0.4, 0.6  # Community wisdom for experienced users
        else:
            ac = alpha_content if alpha_content is not None else self.alpha_content
            af = alpha_cf if alpha_cf is not None else self.alpha_cf

        cb_recs = self.cb.recommend(seed_course_id, top_n=top_n * 3).copy()
        cf_recs = self.cf.recommend(learner_id, top_n=top_n * 3).copy()

        cb_recs["source"] = "content"
        
        if "score_cf" not in cf_recs.columns:
            cf_recs["score_cf"] = cf_recs.index.to_series().max() - cf_recs.index.to_series()
        
        cf_recs["source"] = "collaborative"

        merged = (
            cb_recs.merge(
                cf_recs[["course_id", "score_cf", "source"]],
                on="course_id",
                how="outer",
                suffixes=("_cb", "_cf"),
            )
            .fillna({"content_score": 0.0, "score_cf": 0.0})
        )

        # Normalize score_cf to 0-1 range for hybrid weighting
        if merged["score_cf"].max() > 0:
            merged["score_cf"] = merged["score_cf"] / merged["score_cf"].max()

        merged["hybrid_score"] = ac * merged.get("content_score", 0.0) + af * merged.get("score_cf", 0.0)

        # Stage 2: Re-ranking with ML Model
        # Prepare features for the ranker
        learner_profile = self.learners[self.learners['learner_id'].astype(str) == str(learner_id)]
        if not learner_profile.empty:
            learner_row = learner_profile.iloc[0]
            
            # Use the professional Stage 2 Ranker
            # It handles feature preparation and final sorting
            merged = self.ranker.rank(merged, learner_row.to_dict())
            
            # The ranker returns sorted results with 'ranker_score'
            # Let's map it to 'rerank_score' for our output columns
            if 'ranker_score' in merged.columns:
                merged['rerank_score'] = merged['ranker_score']
                merged['final_score'] = merged['ranker_score']
        else:
            print(f"Warning: Learner profile for {learner_id} not found in learners.csv")
            merged = merged.sort_values("hybrid_score", ascending=False)

        merged = (
            merged.drop_duplicates("course_id")
            .head(top_n)
        )

        cols = ["course_id", "title", "subject", "platform", "url", "rating", "duration_hours", "difficulty", "price", "skills_covered", "prerequisites", "content_score", "score_cf", "rerank_score", "hybrid_score", "final_score"]
        cols = [c for c in cols if c in merged.columns]
        
        final_recs = merged[cols].reset_index(drop=True)
        final_recs['adaptive_alpha'] = ac
        final_recs['is_cold_start'] = is_cold_start
        
        # Log telemetry for Pillar 3 Observability
        latency = (time.time() - start_time) * 1000
        self.tracker.log_recommendation_event(
            learner_id=learner_id,
            recommended_ids=final_recs['course_id'].tolist(),
            latency_ms=latency
        )
        
        return final_recs
        

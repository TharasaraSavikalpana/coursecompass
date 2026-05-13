import numpy as np
import pandas as pd
from .utils import load_courses
from utils.vector_store import VectorStore


class ContentBasedRecommender:
    def __init__(self) -> None:
        self.courses = load_courses()
        self.vector_store = VectorStore()
        
        # Build index if it doesn't exist
        if not self.vector_store.load():
            print("Vector index not found. Building index...")
            self.vector_store.build_index(self.courses)

    def recommend(self, course_id: str, top_n: int = 10) -> pd.DataFrame:
        """Recommend courses using semantic vector search."""
        sim_results = self.vector_store.search_by_id(course_id, top_n)
        
        if not sim_results:
            # Fallback to random if no match found (cold start or missing ID)
            return (
                self.courses.sample(min(top_n, len(self.courses)))
                .reset_index(drop=True)
            )

        rec_ids = [res[0] for res in sim_results]
        scores = {res[0]: res[1] for res in sim_results}

        recs = (
            self.courses[self.courses["course_id"].astype(str).isin(rec_ids)]
            .drop_duplicates("course_id")
            .copy()
        )
        
        # Preserving the semantic order and adding scores for hybrid ranking
        recs['content_score'] = recs['course_id'].astype(str).map(scores)
        recs = recs.sort_values('content_score', ascending=False)

        return recs.reset_index(drop=True)

    def search(self, query: str, top_n: int = 10) -> pd.DataFrame:
        """Search for courses using semantic text query."""
        sim_results = self.vector_store.search_by_text(query, top_n)
        
        if not sim_results:
            return pd.DataFrame()

        rec_ids = [res[0] for res in sim_results]
        scores = {res[0]: res[1] for res in sim_results}

        recs = (
            self.courses[self.courses["course_id"].astype(str).isin(rec_ids)]
            .drop_duplicates("course_id")
            .copy()
        )
        recs['content_score'] = recs['course_id'].astype(str).map(scores)
        recs = recs.sort_values('content_score', ascending=False)

        return recs.reset_index(drop=True)

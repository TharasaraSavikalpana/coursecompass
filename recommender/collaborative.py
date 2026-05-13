import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from .utils import load_courses, load_ratings


class CollaborativeRecommender:
    def __init__(self, n_components: int = 50, random_state: int = 42) -> None:
        self.courses = load_courses()
        self.ratings = load_ratings()

        self.ratings["learner_id"] = self.ratings["learner_id"].astype(str)
        self.ratings["course_id"] = self.ratings["course_id"].astype(str)
        self.courses["course_id"] = self.courses["course_id"].astype(str)

        self.user_item = self.ratings.pivot_table(
            index="learner_id",
            columns="course_id",
            values="implicit_rating",
            aggfunc="mean",
        ).fillna(0.0)

        self.learner_ids = self.user_item.index.tolist()
        self.course_ids = self.user_item.columns.tolist()

        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.latent_user_matrix = self.svd.fit_transform(self.user_item.values)
        self.latent_item_matrix = self.svd.components_

    def _popular_courses(self, top_n: int = 10) -> pd.DataFrame:
        top_courses = (
            self.ratings.groupby("course_id")["implicit_rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
            .index
        )
        return (
            self.courses[self.courses["course_id"].isin(top_courses)]
            [["course_id", "title", "subject", "platform", "url", "rating"]]
            .reset_index(drop=True)
        )

    def recommend(self, learner_id: str, top_n: int = 10) -> pd.DataFrame:
        if learner_id not in self.learner_ids:
            return self._popular_courses(top_n=top_n)

        user_idx = self.learner_ids.index(learner_id)
        user_vector = self.latent_user_matrix[user_idx]
        scores = user_vector @ self.latent_item_matrix

        seen_courses = set(
            self.ratings.loc[self.ratings["learner_id"] == learner_id, "course_id"]
        )
        ranking_indices = np.argsort(scores)[::-1]

        rec_ids = []
        rec_scores = {}
        for idx in ranking_indices:
            cid = self.course_ids[idx]
            if cid not in seen_courses:
                rec_ids.append(cid)
                rec_scores[cid] = scores[idx]
            if len(rec_ids) >= top_n:
                break

        recs = (
            self.courses[self.courses["course_id"].isin(rec_ids)]
            .drop_duplicates("course_id")
            .copy()
        )
        
        recs['score_cf'] = recs['course_id'].map(rec_scores)
        recs = recs.sort_values('score_cf', ascending=False)

        return recs.reset_index(drop=True)

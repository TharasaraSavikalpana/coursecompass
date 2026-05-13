"""
CourseCompass — Multi-Armed Bandit for Exploration vs Exploitation
Thompson Sampling ensures users discover courses they didn't know they needed,
while still primarily recommending high-confidence matches.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime


BANDIT_STATE_PATH = Path("models/checkpoints/bandit_state.json")


class ThompsonSamplingBandit:
    """
    Multi-armed bandit using Thompson Sampling for course exploration.
    
    Each 'arm' is a (subject, platform) pair.
    Rewards: click=0.3, like=0.7, enroll=0.9, complete=1.0, dislike=-0.5
    
    The bandit injects ~20% exploration into recommendations, ensuring
    users see courses from subjects/platforms they haven't tried yet.
    """

    def __init__(self, exploration_rate: float = 0.2):
        self.exploration_rate = exploration_rate
        self.arms: Dict[str, Dict] = {}  # arm_id → {alpha, beta, pulls, rewards}
        self._load_state()

    def _arm_key(self, subject: str, platform: str = "any") -> str:
        return f"{subject}|{platform}"

    def _load_state(self):
        try:
            if BANDIT_STATE_PATH.exists():
                with open(BANDIT_STATE_PATH, "r") as f:
                    data = json.load(f)
                    self.arms = data.get("arms", {})
        except Exception:
            self.arms = {}

    def _save_state(self):
        try:
            BANDIT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(BANDIT_STATE_PATH, "w") as f:
                json.dump({
                    "arms": self.arms,
                    "updated": datetime.now().isoformat(),
                }, f, indent=2)
        except Exception as e:
            print(f"Bandit state save error: {e}")

    def _ensure_arm(self, arm_key: str):
        if arm_key not in self.arms:
            self.arms[arm_key] = {
                "alpha": 1.0,   # Successes + prior
                "beta": 1.0,    # Failures + prior
                "pulls": 0,
                "total_reward": 0.0,
            }

    def update(self, subject: str, platform: str, reward: float):
        """
        Update bandit state after an interaction.
        
        Args:
            subject: Course subject
            platform: Course platform
            reward: Signal weight (0-1 for positive, negative for dislike)
        """
        arm_key = self._arm_key(subject, platform)
        self._ensure_arm(arm_key)

        arm = self.arms[arm_key]
        arm["pulls"] += 1
        arm["total_reward"] += max(reward, 0)

        if reward > 0:
            arm["alpha"] += reward
        else:
            arm["beta"] += abs(reward)

        # Also update the subject-level arm
        subj_key = self._arm_key(subject)
        self._ensure_arm(subj_key)
        self.arms[subj_key]["pulls"] += 1
        self.arms[subj_key]["total_reward"] += max(reward, 0)
        if reward > 0:
            self.arms[subj_key]["alpha"] += reward
        else:
            self.arms[subj_key]["beta"] += abs(reward)

        self._save_state()

    def sample(self, available_arms: List[str]) -> List[Tuple[str, float]]:
        """
        Thompson Sampling: draw from Beta distribution for each arm.
        
        Args:
            available_arms: list of arm keys (subject|platform)
            
        Returns:
            Sorted list of (arm_key, sampled_value) — highest first
        """
        samples = []
        for arm_key in available_arms:
            self._ensure_arm(arm_key)
            arm = self.arms[arm_key]
            sampled_value = np.random.beta(arm["alpha"], arm["beta"])
            samples.append((arm_key, sampled_value))

        return sorted(samples, key=lambda x: x[1], reverse=True)

    def select_exploration_courses(
        self,
        recommendations_df,
        all_courses_df,
        n_explore: int = 2,
    ):
        """
        Select exploration courses to inject into recommendations.
        
        Picks courses from underexplored subjects/platforms that the user
        hasn't interacted with much.
        
        Args:
            recommendations_df: Current recommendations (exploitation)
            all_courses_df: Full course catalog
            n_explore: Number of exploration courses to inject
            
        Returns:
            DataFrame of exploration courses to append
        """
        import pandas as pd

        if all_courses_df is None or all_courses_df.empty:
            return pd.DataFrame()

        # Get subjects already in recommendations
        rec_subjects = set()
        if not recommendations_df.empty and "subject" in recommendations_df.columns:
            rec_subjects = set(recommendations_df["subject"].unique())

        # Find underexplored subjects
        all_subjects = all_courses_df["subject"].unique().tolist()
        underexplored = []

        for subj in all_subjects:
            arm_key = self._arm_key(subj)
            self._ensure_arm(arm_key)
            arm = self.arms[arm_key]
            # Low pulls = underexplored
            if arm["pulls"] < 5 and subj not in rec_subjects:
                underexplored.append((subj, arm["pulls"]))

        if not underexplored:
            # All subjects explored — pick lowest-pulled ones
            for subj in all_subjects:
                if subj not in rec_subjects:
                    arm_key = self._arm_key(subj)
                    underexplored.append((subj, self.arms.get(arm_key, {}).get("pulls", 0)))

        # Sort by pulls (ascending) — least explored first
        underexplored.sort(key=lambda x: x[1])

        explore_courses = pd.DataFrame()
        for subj, _ in underexplored[:n_explore]:
            candidates = all_courses_df[all_courses_df["subject"] == subj]
            if not candidates.empty:
                # Pick a high-rated course from this subject
                top = candidates.sort_values("rating", ascending=False).head(1)
                explore_courses = pd.concat([explore_courses, top])

        return explore_courses.head(n_explore)

    def get_stats(self) -> Dict:
        """Get bandit statistics for display."""
        stats = {}
        for arm_key, arm in self.arms.items():
            if arm["pulls"] > 0:
                stats[arm_key] = {
                    "pulls": arm["pulls"],
                    "avg_reward": round(arm["total_reward"] / arm["pulls"], 3),
                    "alpha": round(arm["alpha"], 2),
                    "beta": round(arm["beta"], 2),
                    "explore_score": round(np.random.beta(arm["alpha"], arm["beta"]), 3),
                }
        return stats


# ── Module-level singleton ───────────────────────────────
_bandit = None

def get_bandit() -> ThompsonSamplingBandit:
    global _bandit
    if _bandit is None:
        _bandit = ThompsonSamplingBandit()
    return _bandit

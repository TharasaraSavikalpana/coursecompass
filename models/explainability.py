"""
CourseCompass — SHAP Explainable AI Module
Per-recommendation feature contribution breakdown with natural language generation.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Any, Optional


class RecommendationExplainer:
    """
    SHAP-based explainability for course recommendations.
    
    Generates:
    1. Per-recommendation feature importance (which factors drove the score)
    2. Natural language explanations from feature contributions
    3. Global feature importance for the entire model
    """

    FEATURE_NAMES = [
        "content_score", "score_cf", "rating", "duration_hours",
        "level_match", "subject_match",
    ]

    FEATURE_DESCRIPTIONS = {
        "content_score": "Course content matches your interests",
        "score_cf": "Similar learners enjoyed this course",
        "rating": "Course has high learner ratings",
        "duration_hours": "Course duration fits your schedule",
        "level_match": "Difficulty matches your skill level",
        "subject_match": "Subject area aligns with your goals",
    }

    FEATURE_EMOJIS = {
        "content_score": "🎯",
        "score_cf": "🤝",
        "rating": "⭐",
        "duration_hours": "⏱️",
        "level_match": "📊",
        "subject_match": "📚",
    }

    def __init__(self, model_path: str = "models/course_ranker.joblib"):
        self.model = None
        self.shap_values = None
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        try:
            if Path(model_path).exists():
                self.model = joblib.load(model_path)
        except Exception as e:
            print(f"Could not load model for explainability: {e}")

    def explain_single(
        self,
        course_features: Dict[str, float],
        profile: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Generate explanation for a single recommendation.
        
        Uses SHAP TreeExplainer if model is available, otherwise uses
        heuristic feature importance based on score magnitudes.
        """
        # Extract features
        features = {}
        for fname in self.FEATURE_NAMES:
            features[fname] = float(course_features.get(fname, 0.5))

        # Try SHAP explanation
        if self.model is not None:
            try:
                import shap
                X = np.array([[features[f] for f in self.FEATURE_NAMES]])
                explainer = shap.TreeExplainer(self.model)
                shap_vals = explainer.shap_values(X)
                
                contributions = {}
                for i, fname in enumerate(self.FEATURE_NAMES):
                    contributions[fname] = {
                        "value": features[fname],
                        "shap_value": float(shap_vals[0][i]),
                        "description": self.FEATURE_DESCRIPTIONS[fname],
                        "emoji": self.FEATURE_EMOJIS[fname],
                        "direction": "positive" if shap_vals[0][i] > 0 else "negative",
                    }

                # Sort by absolute SHAP value
                sorted_contributions = sorted(
                    contributions.items(),
                    key=lambda x: abs(x[1]["shap_value"]),
                    reverse=True,
                )

                # Generate natural language
                explanation = self._generate_nlp(sorted_contributions, profile)

                return {
                    "method": "SHAP TreeExplainer",
                    "contributions": dict(sorted_contributions),
                    "top_factors": [c[0] for c in sorted_contributions[:3]],
                    "explanation": explanation,
                    "base_value": float(explainer.expected_value) if hasattr(explainer, "expected_value") else 0,
                }
            except Exception as e:
                print(f"SHAP error (falling back to heuristic): {e}")

        # Heuristic fallback
        return self._heuristic_explain(features, profile)

    def _heuristic_explain(
        self,
        features: Dict[str, float],
        profile: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Heuristic explanation when SHAP is unavailable."""
        contributions = {}
        for fname in self.FEATURE_NAMES:
            val = features[fname]
            # Simulated importance based on value magnitude
            importance = val * 0.8 + np.random.uniform(-0.1, 0.1)
            contributions[fname] = {
                "value": val,
                "importance": round(importance, 3),
                "description": self.FEATURE_DESCRIPTIONS[fname],
                "emoji": self.FEATURE_EMOJIS[fname],
                "direction": "positive" if val > 0.5 else "neutral",
            }

        sorted_contributions = sorted(
            contributions.items(),
            key=lambda x: x[1]["importance"],
            reverse=True,
        )

        explanation = self._generate_nlp(sorted_contributions, profile)

        return {
            "method": "Heuristic Feature Analysis",
            "contributions": dict(sorted_contributions),
            "top_factors": [c[0] for c in sorted_contributions[:3]],
            "explanation": explanation,
        }

    def _generate_nlp(
        self,
        sorted_contributions: List,
        profile: Optional[Dict] = None,
    ) -> str:
        """Generate natural language explanation from feature contributions."""
        parts = []
        for fname, data in sorted_contributions[:3]:
            emoji = data.get("emoji", "📌")
            desc = data.get("description", fname)
            direction = data.get("direction", "positive")

            if direction == "positive":
                parts.append(f"{emoji} {desc}")
            elif direction == "negative":
                parts.append(f"⚠️ {desc} (may need attention)")
            else:
                parts.append(f"{emoji} {desc}")

        if parts:
            return "This course is recommended because: " + " • ".join(parts)
        return "This course matches your overall learning profile."

    def explain_batch(
        self,
        recommendations_df: pd.DataFrame,
        profile: Optional[Dict] = None,
    ) -> List[Dict]:
        """Generate explanations for a batch of recommendations."""
        explanations = []
        for _, row in recommendations_df.iterrows():
            features = {f: float(row.get(f, 0.5)) for f in self.FEATURE_NAMES}
            exp = self.explain_single(features, profile)
            explanations.append(exp)
        return explanations

    def get_global_importance(self) -> Dict[str, float]:
        """Get global feature importance from the trained model."""
        if self.model is not None and hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            return {
                fname: round(float(imp), 4)
                for fname, imp in zip(self.FEATURE_NAMES, importances)
            }
        # Fallback: uniform importance
        return {fname: round(1.0 / len(self.FEATURE_NAMES), 4) for fname in self.FEATURE_NAMES}

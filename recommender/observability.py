import pandas as pd
import numpy as np
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

class ObservabilityTracker:
    def __init__(self, log_path: str = 'logs/observability_metrics.json'):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_log_exists()

    def _ensure_log_exists(self):
        if not self.log_path.exists():
            with open(self.log_path, 'w') as f:
                json.dump([], f)

    def log_recommendation_event(
        self, 
        learner_id: str, 
        recommended_ids: List[str], 
        latency_ms: float,
        model_version: str = "v2.0-two-stage"
    ):
        """Log a single recommendation event for later analysis."""
        event = {
            'timestamp': datetime.now().isoformat(),
            'learner_id': str(learner_id),
            'recommended_ids': [str(rid) for rid in recommended_ids],
            'latency_ms': latency_ms,
            'model_version': model_version,
            'num_recs': len(recommended_ids)
        }
        
        try:
            with open(self.log_path, 'r+') as f:
                data = json.load(f)
                data.append(event)
                # Keep last 1000 events to prevent file bloat
                if len(data) > 1000:
                    data = data[-1000:]
                f.seek(0)
                json.dump(data, f, indent=2)
                f.truncate()
        except Exception as e:
            print(f"Error logging observability event: {e}")

    def get_metrics(self, total_courses: int) -> Dict[str, Any]:
        """Calculate system health metrics from logged events."""
        try:
            with open(self.log_path, 'r') as f:
                events = json.load(f)
        except:
            return {}

        if not events:
            return {"status": "No data"}

        df = pd.DataFrame(events)
        
        # 1. Catalog Coverage
        all_recommended = set()
        for ids in df['recommended_ids']:
            all_recommended.update(ids)
        
        coverage = (len(all_recommended) / total_courses) * 100 if total_courses > 0 else 0
        
        # 2. Average Latency
        avg_latency = df['latency_ms'].mean()
        
        # 3. Personalization Diversity (Entropy-like)
        # Ratio of unique courses to total recommendations
        total_recs_count = df['num_recs'].sum()
        diversity_score = (len(all_recommended) / total_recs_count) * 100 if total_recs_count > 0 else 0

        return {
            'collection_period': f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            'total_events': len(df),
            'catalog_coverage_pct': round(coverage, 2),
            'avg_latency_ms': round(avg_latency, 2),
            'diversity_score': round(diversity_score, 2),
            'health_status': 'Healthy' if avg_latency < 500 else 'Degraded'
        }

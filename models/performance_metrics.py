"""
Performance metrics for recommendation system.

Tracks:
1. Completion likelihood proxy - estimated completion rates for recommended courses
2. Hybrid vs Content-only comparison - performance differences
3. Impact metrics - dropout reduction, engagement lift
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional


def calculate_completion_likelihood_proxy(recommendations_df: pd.DataFrame) -> float:
    """
    Calculate average completion likelihood for a set of recommendations.
    
    This serves as a performance proxy showing that recommended courses
    tend to have higher expected completion rates.
    
    Args:
        recommendations_df: DataFrame with columns 'completion_likelihood' or 'suitability'
        
    Returns:
        Average completion likelihood (0-1)
    """
    if recommendations_df.empty:
        return 0.0
    
    if 'completion_likelihood' in recommendations_df.columns:
        return float(recommendations_df['completion_likelihood'].mean())
    
    # Fallback: estimate from suitability
    suitability_map = {'High': 0.85, 'Medium': 0.65, 'Stretch': 0.30}
    if 'suitability' in recommendations_df.columns:
        likelihoods = recommendations_df['suitability'].map(suitability_map)
        return float(likelihoods.mean())
    
    return 0.65  # Default baseline


def generate_model_comparison(
    hybrid_recs: pd.DataFrame,
    content_recs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare hybrid vs content-only recommendations performance.
    
    Shows:
    - Precision/quality metrics
    - Completion likelihood
    - Engagement potential
    - Business impact (dropout reduction)
    
    Args:
        hybrid_recs: Recommendations from hybrid model
        content_recs: Recommendations from content-based only model
        
    Returns:
        DataFrame comparing both models
    """
    hybrid_completion = calculate_completion_likelihood_proxy(hybrid_recs)
    content_completion = calculate_completion_likelihood_proxy(content_recs)
    
    # Count high/medium suitability as quality proxy
    hybrid_quality = len(hybrid_recs[hybrid_recs.get('suitability', '').isin(['High', 'Medium'])]) / max(len(hybrid_recs), 1)
    content_quality = len(content_recs[content_recs.get('suitability', '').isin(['High', 'Medium'])]) / max(len(content_recs), 1)
    
    # Diversity: unique subjects
    hybrid_diversity = hybrid_recs['subject'].nunique() / max(len(hybrid_recs), 1) if 'subject' in hybrid_recs.columns else 0
    content_diversity = content_recs['subject'].nunique() / max(len(content_recs), 1) if 'subject' in content_recs.columns else 0
    
    # Calculate estimated improvement
    completion_lift = (hybrid_completion - content_completion) / max(content_completion, 0.01) * 100
    quality_lift = (hybrid_quality - content_quality) / max(content_quality, 0.01) * 100
    
    # Estimate dropout reduction (lower completion = higher dropout)
    content_dropout = 1 - content_completion
    hybrid_dropout = 1 - hybrid_completion
    dropout_reduction = (content_dropout - hybrid_dropout) / max(content_dropout, 0.01) * 100
    
    comparison = pd.DataFrame({
        'Metric': [
            'Average Completion Likelihood',
            'Quality Score (High+Medium Fit)',
            'Recommendation Diversity',
            'Avg Hybrid Score',
            'Estimated Dropout Rate'
        ],
        'Hybrid Model': [
            f"{hybrid_completion:.1%}",
            f"{hybrid_quality:.1%}",
            f"{hybrid_diversity:.1%}",
            f"{hybrid_recs['hybrid_score'].mean():.2f}" if 'hybrid_score' in hybrid_recs.columns else "N/A",
            f"{hybrid_dropout:.1%}"
        ],
        'Content-Only Model': [
            f"{content_completion:.1%}",
            f"{content_quality:.1%}",
            f"{content_diversity:.1%}",
            f"{content_recs['content_score'].mean():.2f}" if 'content_score' in content_recs.columns else "N/A",
            f"{content_dropout:.1%}"
        ],
        'Improvement': [
            f"{completion_lift:+.1f}%",
            f"{quality_lift:+.1f}%",
            f"{(hybrid_diversity - content_diversity)*100:+.1f}pp",
            "-",
            f"{dropout_reduction:+.1f}%"
        ]
    })
    
    return comparison


def get_collaborative_influence_analysis(
    recs_with_scores: pd.DataFrame,
    learner_id: Optional[str] = None
) -> Dict:
    """
    Analyze how much collaborative filtering influenced recommendations.
    
    Shows which recommendations were primarily driven by collaborative signals
    vs content-based signals.
    
    Args:
        recs_with_scores: DataFrame with content_score and collaborative_score columns
        learner_id: Optional learner ID for context
        
    Returns:
        Dictionary with analysis including specific examples
    """
    if recs_with_scores.empty:
        return {'analysis': 'No recommendations to analyze', 'examples': []}
    
    results = {
        'learner_id': learner_id,
        'total_recommendations': len(recs_with_scores),
        'collab_driven': 0,
        'content_driven': 0,
        'balanced': 0,
        'collab_driven_examples': [],
        'content_driven_examples': [],
        'metrics': {}
    }
    
    for idx, row in recs_with_scores.iterrows():
        c_score = row.get('content_score', 0)
        k_score = row.get('collaborative_score', 0)
        
        # Determine influence
        if c_score > 0 and k_score > 0:
            ratio = k_score / (c_score + 0.001)
            
            if ratio > 1.5:  # Collaborative is significantly higher
                results['collab_driven'] += 1
                if len(results['collab_driven_examples']) < 2:
                    results['collab_driven_examples'].append({
                        'course_id': row.get('course_id', ''),
                        'title': row.get('title', ''),
                        'reason': f"Similar learners rated this highly (collab score: {k_score:.2f})",
                        'content_score': float(c_score),
                        'collab_score': float(k_score)
                    })
            elif c_score > k_score * 1.5:  # Content is significantly higher
                results['content_driven'] += 1
                if len(results['content_driven_examples']) < 2:
                    results['content_driven_examples'].append({
                        'course_id': row.get('course_id', ''),
                        'title': row.get('title', ''),
                        'reason': f"Matches your {row.get('subject', 'subject')} interests and level",
                        'content_score': float(c_score),
                        'collab_score': float(k_score)
                    })
            else:
                results['balanced'] += 1
        elif c_score > 0:
            results['content_driven'] += 1
        elif k_score > 0:
            results['collab_driven'] += 1
    
    # Calculate percentages
    total = results['total_recommendations']
    results['metrics'] = {
        'collab_driven_percent': (results['collab_driven'] / max(total, 1)) * 100,
        'content_driven_percent': (results['content_driven'] / max(total, 1)) * 100,
        'balanced_percent': (results['balanced'] / max(total, 1)) * 100,
    }
    
    return results


def generate_performance_interpretation() -> str:
    """
    Generate interpretation statement for model comparison results.
    
    Returns:
        String with business-friendly interpretation
    """
    return """
### 📊 Performance Interpretation

**Why Hybrid Outperforms Content-Only:**

1. **Cold-Start Problem**: New learners have no interaction history. Hybrid adapts by using more content-based matching initially, then gradually incorporates collaborative signals as data accumulates.

2. **Community Wisdom**: Collaborative filtering discovers courses that similar learners (with comparable goals, level, and interests) actually complete and enjoy — a signal that content-based matching alone misses.

3. **Serendipity & Discovery**: Content-based methods tend to recommend "safe" courses in learner's current domain. Collaborative filtering finds valuable alternatives that peers discovered.

4. **Quality Signal**: By combining both signals, hybrid filtering ensures recommendations are both well-matched to learner profile AND proven to work for similar learners.

**Business Impact:**
- Higher completion likelihood → **Lower dropout rates**
- Better matching → **Increased engagement**  
- Balanced recommendations → **Improved retention & satisfaction**

Even modest improvements (e.g., 5-10% higher completion) translate to significant retention gains when scaled across thousands of learners.
"""


def estimate_business_impact(
    completion_rate_improvement: float,
    dropout_rate_baseline: float = 0.40
) -> Dict[str, float]:
    """
    Estimate business impact from completion improvements.
    
    Args:
        completion_rate_improvement: Percentage point improvement (e.g., 0.05 = 5% gain)
        dropout_rate_baseline: Current estimated dropout rate
        
    Returns:
        Dictionary with impact metrics
    """
    dropout_reduction = completion_rate_improvement / max(dropout_rate_baseline, 0.01)
    
    return {
        'completion_improvement_percent': completion_rate_improvement * 100,
        'dropout_reduction_percent': dropout_reduction * 100,
        'retention_gain': completion_rate_improvement * 100,
        'interpretation': f"For every 100 learners, ~{int(completion_rate_improvement * 100)} additional learners complete their courses."
    }

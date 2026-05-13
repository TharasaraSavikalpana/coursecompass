"""
CourseCompass — About Page
Bsc Data Science Project Showcase — System Architecture, 
Algorithm Design, and Research Methodology.
"""

import streamlit as st
from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="About — CourseCompass", page_icon="ℹ️", layout="wide")
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "About"

st.markdown("""
<style>
.about-header {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4, #8b5cf6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.5rem;
}
.about-subtitle {
    text-align: center; color: #94a3b8; font-size: 1.05rem; margin-bottom: 2rem;
}
.tech-badge {
    display: inline-block; padding: 5px 14px; margin: 4px;
    border-radius: 20px; font-size: 0.8rem; font-weight: 600;
    border: 1px solid rgba(59,130,246,0.3); color: #cbd5e1;
    background: rgba(59,130,246,0.08);
}
.section-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.15); border-radius: 16px;
    padding: 1.5rem; margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="about-header">CourseCompass</div>', unsafe_allow_html=True)
st.markdown('<div class="about-subtitle">AI-Powered Self-Learning Course Recommendation System</div>', unsafe_allow_html=True)

# ── Project Context ──────────────────────────────────────
st.markdown("""
<div class="section-card">
<strong>📎 Bsc Data Science — Final Project</strong><br>
<span style="color:#94a3b8;">
This system was developed as part of a BSc Data Science project to address the challenge of course selection in online learning environments. The system applies data driven recommendation techniques to provide personalized course suggestions based on learner preferences and interaction behaviour. A hybrid recommendation approach is used to improve recommendation relevance while addressing limitations such as cold start and data sparsity.
</span>
</div>
""", unsafe_allow_html=True)

# ── Technology Stack ────────────────────────────────────
st.markdown("### 🧰 Technology Stack")

techs = [
    "Python", "Streamlit", "LangChain", "OpenAI GPT-4o", "FAISS",
    "Sentence-Transformers", "scikit-learn", "GradientBoosting", "SHAP",
    "Plotly", "SQLite", "Tavily", "Google Gemini", "Pandas", "NumPy",
]
badges_html = " ".join(f'<span class="tech-badge">{t}</span>' for t in techs)
st.markdown(badges_html, unsafe_allow_html=True)

st.markdown("---")

# ── System Architecture ──────────────────────────────────
st.markdown("### 🏗️ System Architecture")

st.markdown("""
```mermaid
graph TB
    UI[Streamlit Frontend] --> Agent[LangChain ReAct Agent]
    Agent --> T1[Course Search Tool]
    Agent --> T2[Recommendation Engine Tool]
    Agent --> T3[Web Search Tool - Tavily]
    Agent --> T4[Learning Path Tool]
    Agent --> T5[Course Comparison Tool]
    Agent --> T6[Skill Gap Analyzer]
    Agent --> T7[Course Detail Tool]
    Agent --> T8[Explain Tool - SHAP]
    T2 --> Pipeline[multi-stage recommendation pipeline]
    Pipeline --> L1[L1: Candidate Retrieval]
    Pipeline --> L2[L2: Feature Engineering]
    Pipeline --> L3[L3: Learning-to-Rank]
    Pipeline --> L4[L4: Multi-Armed Bandit]
    Pipeline --> L5[L5: MMR Diversity]
    Pipeline --> L6[L6: Temporal Decay]
    Pipeline --> L7[L7: Business Rules]
    Pipeline --> L8[L8: SHAP Explainability]
    L3 --> OL[Online Learner]
    OL --> FB[Feedback Loop]
    FB --> L3
```
""")

# ── Algorithm Design ─────────────────────────────────────
st.markdown("---")
st.markdown("### 🧮 Algorithm Design")

with st.expander("📐 Hybrid Scoring Formula", expanded=True):
    st.markdown(r"""
    The hybrid recommendation score combines content-based and collaborative filtering signals
    with an adaptive weighting parameter α:
    
    $$S_{hybrid} = \alpha \cdot S_{content} + (1-\alpha) \cdot S_{collaborative}$$
    
    Where α is determined by the cold-start adaptive function:
    
    $$\alpha = \begin{cases} 0.85 & \text{if } n_{interactions} < 3 \text{ (cold start)} \\ 0.85 - 0.35 \cdot \frac{n - 3}{6} & \text{if } 3 \leq n < 9 \text{ (warm-up)} \\ 0.50 & \text{if } n \geq 9 \text{ (warm user)} \end{cases}$$
    
    The final score is then re-ranked by a GradientBoosting Learning-to-Rank model
    (Layer 3) and diversified using MMR (Layer 5):
    
    $$S_{final} = \lambda \cdot S_{relevance} - (1-\lambda) \cdot \max_{j \in S} sim(d_i, d_j)$$
    
    Where λ = 0.7 balances relevance with diversity.
    """)

with st.expander("🔄 Online Learning Mechanism"):
    st.markdown("""
    The system implements **incremental/online learning** through:
    
    1. **Signal Collection**: Every user interaction (view, click, like, enroll, complete) 
       generates a feedback signal with weighted importance
    2. **Buffer Accumulation**: Signals are buffered (default: 50 interactions)
    3. **Warm-Start Retraining**: When buffer is full, GradientBoostingRegressor is 
       retrained with `warm_start=True`, adding new trees to the existing model
    4. **Model Versioning**: Each retrained model is checkpointed with performance metrics
    5. **Automated Rollback**: If new model degrades (measured by NDCG), 
       system reverts to previous checkpoint
    
    **Signal Weights:**
    | Interaction | Weight |
    |------------|--------|
    | View | 0.1 |
    | Click | 0.3 |
    | Like | 0.7 |
    | Enroll | 0.9 |
    | Complete | 1.0 |
    | Not Interested | -0.5 |
    """)

with st.expander("🎰 Multi-Armed Bandit (Thompson Sampling)"):
    st.markdown(r"""
    To balance **exploration vs exploitation**, we use Thompson Sampling:
    
    Each subject-platform combination is an "arm" with Beta distribution parameters:
    
    $$\theta_i \sim Beta(\alpha_i, \beta_i)$$
    
    - **Exploitation (80%)**: Recommend highest-scored courses from the hybrid pipeline
    - **Exploration (20%)**: Inject courses from underexplored subjects sampled via Thompson Sampling
    
    This ensures users discover courses they didn't know they needed, while still 
    primarily receiving relevant recommendations.
    """)

with st.expander("📊 Evaluation Methodology"):
    st.markdown("""
    **Offline Evaluation (Temporal Split):**
    - Training: First 80% of each user's interactions (chronologically)
    - Testing: Last 20% of interactions
    - Metrics: Precision@K, Recall@K, NDCG@K, MAP, MRR, Hit Rate (K=5,10,20)
    
    **Beyond-Accuracy Metrics:**
    - Catalog Coverage: % of courses appearing in any recommendation
    - Gini Diversity Index: Evenness of recommendation distribution
    - Novelty: Average inverse popularity of recommended items
    
    **Cold-Start Analysis:**
    - Users bucketed by interaction count (0-2, 3-5, 6-10, 11-20, 20+)
    - Performance tracked per bucket to evaluate cold-start handling
    
    **Statistical Significance:**
    - Paired t-test and Wilcoxon signed-rank test for model comparison
    """)

# ── AI Agent Capabilities ──────────────────────────────
st.markdown("---")
st.markdown("### 🧠 AI Agent Capabilities")

st.markdown("""
The system uses a **LangChain ReAct (Reasoning + Acting)** agent powered by 
GPT-4o-mini with 8 specialized tools:

| Tool | Purpose | When Used |
|------|---------|-----------|
| `course_search` | Semantic FAISS search | "Find Python courses" |
| `get_recommendations` | Full multi-stage recommendation pipeline | "Recommend courses for me" |
| `web_search` | Real-time internet search (Tavily) | "Latest AI courses on Coursera?" |
| `generate_learning_path` | Career-oriented curriculum | "Build me a Data Scientist path" |
| `compare_courses` | Side-by-side comparison | "Compare ML courses across platforms" |
| `analyze_skill_gap` | Skill gap analysis | "What skills do I need?" |
| `get_course_detail` | Full course information | "Tell me about course X" |
| `explain_recommendation` | SHAP-based reasoning | "Why was this course recommended?" |

The agent **reasons step-by-step** (ReAct pattern), deciding which tool to use
based on the user's query. This is transparent — users can see the reasoning chain.
""")

# ── Ethical Considerations ──────────────────────────────
st.markdown("---")
st.markdown("### ⚖️ Ethical AI & Data Privacy")

st.markdown("""
<div class="section-card">
<strong>Data Privacy & GDPR Compliance:</strong>
<ul style="color:#94a3b8;">
<li>All user data is stored locally (SQLite) and never transmitted externally</li>
<li>Password hashing using SHA-256 for authentication</li>
<li>Guest mode available — no registration required</li>
<li>CASCADE deletion ensures user removal scrubs all associated data</li>
</ul>

<strong>Fairness & Bias Mitigation:</strong>
<ul style="color:#94a3b8;">
<li>MMR diversity re-ranking prevents platform/subject bias</li>
<li>Multi-armed bandit ensures underrepresented subjects get explored</li>
<li>SHAP explainability enables auditing of feature contributions</li>
<li>Platform caps prevent any single platform from dominating recommendations</li>
</ul>

<strong>Transparency:</strong>
<ul style="color:#94a3b8;">
<li>Every recommendation includes an explanation of why it was suggested</li>
<li>AI Agent reasoning chains are visible to users</li>
<li>Model performance metrics are publicly accessible in the Insights dashboard</li>
</ul>
</div>
""", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#64748b; padding:1rem;">
    <strong>CourseCompass v2.0</strong> - Personalized Course Recommendation System Recommendation System<br>
    Built for BSc Data Science Final Project | © 2026
    By R.A.T. Savikalpana

</div>
""", unsafe_allow_html=True)

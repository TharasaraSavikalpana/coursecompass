"""
CourseCompass — Main Application Entry Point
AI-Powered Self-Learning Course Recommendation System
Clean, compact home page — no wasted space.
"""

import streamlit as st
from PIL import Image
from utils.navigation import hide_default_sidebar, render_sidebar
from utils.auth import initialize_auth_state

st.set_page_config(
    page_title="CourseCompass — AI Course Recommendations",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_auth_state()
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "Home"

# ── Premium CSS ──────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Kill all default Streamlit top padding */
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}
header[data-testid="stHeader"] {
    display: none !important;
}

/* Hero — compact and punchy */
.hero-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 1rem;
    margin-bottom: 0.2rem;
}
.hero-logo {
    width: 52px;
    height: 52px;
    border-radius: 14px;
}
.hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 50%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero-tagline {
    text-align: center;
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 0.6rem;
}
.hero-badge {
    display: flex;
    justify-content: center;
    margin-bottom: 1rem;
}
.hero-badge span {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

/* Stat bar */
.stat-bar {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.6rem;
    margin-bottom: 1.2rem;
}
.stat-item {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 14px;
    padding: 0.9rem 0.8rem;
    text-align: center;
    transition: all 0.3s ease;
}
.stat-item:hover {
    border-color: rgba(59,130,246,0.45);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(59,130,246,0.12);
}
.stat-val {
    font-family: 'Inter', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-lbl {
    color: #64748b;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-top: 0.15rem;
}

/* Action cards */
.action-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.8rem;
    margin-bottom: 0.5rem;
}
.action-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
    border: 1px solid rgba(59,130,246,0.18);
    border-radius: 18px;
    padding: 1.3rem 1rem;
    text-align: center;
    transition: all 0.3s ease;
}
.action-card:hover {
    border-color: rgba(59,130,246,0.5);
    transform: translateY(-3px);
    box-shadow: 0 10px 28px rgba(59,130,246,0.18);
}
.action-card.primary {
    border-color: rgba(99,102,241,0.35);
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(30,41,59,0.9));
}
.action-card.primary:hover {
    border-color: rgba(99,102,241,0.6);
    box-shadow: 0 10px 28px rgba(99,102,241,0.2);
}
.action-icon { font-size: 2rem; margin-bottom: 0.5rem; }
.action-title {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 0.25rem;
}
.action-desc {
    color: #64748b;
    font-size: 0.75rem;
    line-height: 1.4;
}

/* AI teaser */
.ai-teaser {
    background: linear-gradient(135deg, rgba(99,102,241,0.06), rgba(59,130,246,0.06));
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 18px;
    padding: 1.3rem 1.5rem;
    margin: 0.8rem 0;
}
.ai-teaser-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.6rem;
}
.ai-teaser-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #e2e8f0;
}
.ai-teaser-sub {
    color: #64748b;
    font-size: 0.8rem;
    margin-bottom: 0.8rem;
}

/* Feature pills */
.features-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem;
}
.feature-pill {
    background: rgba(30,41,59,0.7);
    border: 1px solid rgba(59,130,246,0.12);
    border-radius: 12px;
    padding: 0.9rem;
    transition: all 0.2s ease;
}
.feature-pill:hover {
    border-color: rgba(59,130,246,0.35);
}
.feat-title {
    font-weight: 700;
    color: #e2e8f0;
    font-size: 0.85rem;
    margin-bottom: 0.2rem;
}
.feat-desc {
    color: #64748b;
    font-size: 0.72rem;
    line-height: 1.4;
}
</style>
""", unsafe_allow_html=True)


# ── Hero (compact) ───────────────────────────────────────
try:
    logo = Image.open("assets/images/logo/logo.png")
    col_l, col_c, col_r = st.columns([2.2, 0.8, 2.2])
    with col_c:
        st.image(logo, width=56)
except Exception:
    pass

st.markdown('<div style="text-align:center"><span class="hero-title">CourseCompass</span></div>', unsafe_allow_html=True)
st.markdown('<div class="hero-tagline">AI-Powered Self-Learning Course Recommendation Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-badge"><span>🧠 Powered by LangChain + GPT-4o + Gemini + 8-Layer ML Pipeline</span></div>', unsafe_allow_html=True)


# ── Stats bar ────────────────────────────────────────────
try:
    from utils.data_loader import load_courses, load_learners, load_interactions
    courses = load_courses()
    learners = load_learners()
    interactions = load_interactions()
    n_courses = len(courses) if courses is not None else 20000
    n_platforms = courses['platform'].nunique() if courses is not None and not courses.empty else 12
    n_learners = len(learners) if learners is not None else 10000
    n_interactions = len(interactions) if interactions is not None else 100000
except Exception:
    n_courses, n_platforms, n_learners, n_interactions = 20000, 12, 10000, 100000

st.markdown(f"""
<div class="stat-bar">
    <div class="stat-item"><div class="stat-val">{n_courses:,}</div><div class="stat-lbl">Courses</div></div>
    <div class="stat-item"><div class="stat-val">{n_platforms}</div><div class="stat-lbl">Platforms</div></div>
    <div class="stat-item"><div class="stat-val">{n_learners:,}</div><div class="stat-lbl">Learners</div></div>
    <div class="stat-item"><div class="stat-val">{n_interactions:,}</div><div class="stat-lbl">Interactions</div></div>
</div>
""", unsafe_allow_html=True)


# ── Quick Actions ────────────────────────────────────────
st.markdown("### ✨ What would you like to do?")

st.markdown("""
<div class="action-grid">
    <div class="action-card primary">
        <div class="action-icon">🧠</div>
        <div class="action-title">AI Assistant</div>
        <div class="action-desc">Chat with AI — find courses, study plans, career advice, Q&A</div>
    </div>
    <div class="action-card">
        <div class="action-icon">🔍</div>
        <div class="action-title">Explore Courses</div>
        <div class="action-desc">Semantic search across 20,000+ courses on 12 platforms</div>
    </div>
    <div class="action-card">
        <div class="action-icon">🎯</div>
        <div class="action-title">Recommendations</div>
        <div class="action-desc">ML-powered picks with SHAP explainability</div>
    </div>
    <div class="action-card">
        <div class="action-icon">🛤️</div>
        <div class="action-title">Learning Path</div>
        <div class="action-desc">Career-focused course sequences & roadmaps</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Action buttons (Streamlit needs real buttons for navigation)
b1, b2, b3, b4 = st.columns(4)
with b1:
    if st.button("Open AI Assistant", use_container_width=True, type="primary", key="go_ai"):
        st.switch_page("pages/AI_Assistant.py")
with b2:
    if st.button("Open Explorer", use_container_width=True, key="go_explore"):
        st.switch_page("pages/Course_Explorer.py")
with b3:
    if st.button("Get Recommendations", use_container_width=True, key="go_rec"):
        st.switch_page("pages/Recommendations.py")
with b4:
    if st.button("Build Path", use_container_width=True, key="go_path"):
        st.switch_page("pages/Learning_Path.py")


# ── AI Teaser ────────────────────────────────────────────
st.markdown("""
<div class="ai-teaser">
    <div class="ai-teaser-header">
        <span style="font-size:1.3rem">🧠</span>
        <span class="ai-teaser-title">Try the AI Learning Assistant</span>
    </div>
    <div class="ai-teaser-sub">Ask anything — our AI uses reasoning chains with 10 specialized tools to help you learn smarter</div>
</div>
""", unsafe_allow_html=True)

prompt_cols = st.columns(4)
prompts = [
    ("🔍 Find Python courses", "Find Python courses for beginners"),
    ("🛤️ Data Scientist path", "Build me a learning path to become a Data Scientist"),
    ("📝 ML study plan", "Create a 4-week study plan for Machine Learning"),
    ("📊 Compare platforms", "Compare ML courses on Coursera vs Udemy"),
]
for col, (label, prompt) in zip(prompt_cols, prompts):
    with col:
        if st.button(label, use_container_width=True, key=f"t_{label[:8]}"):
            st.session_state.ai_prefill_prompt = prompt
            st.switch_page("pages/AI_Assistant.py")


# ── Feature Pills ────────────────────────────────────────
st.markdown("---")
st.markdown("### 🚀 System Capabilities")

st.markdown("""
<div class="features-grid">
    <div class="feature-pill">
        <div class="feat-title">🧠 Dual AI Engine (GPT-4o + Gemini)</div>
        <div class="feat-desc">10 specialized tools. Step-by-step reasoning for every query.</div>
    </div>
    <div class="feature-pill">
        <div class="feat-title">🔄 Self-Learning Model</div>
        <div class="feat-desc">Learns from every interaction — likes, clicks, enrollments.</div>
    </div>
    <div class="feature-pill">
        <div class="feat-title">📊 8-Layer ML Pipeline</div>
        <div class="feat-desc">Retrieval → Features → Rank → Bandit → MMR → Decay → Rules → Explain</div>
    </div>
    <div class="feature-pill">
        <div class="feat-title">🌐 12+ Platform Search</div>
        <div class="feat-desc">Coursera, edX, Udemy, LinkedIn Learning & more in one place.</div>
    </div>
    <div class="feature-pill">
        <div class="feat-title">🛤️ Career Learning Paths</div>
        <div class="feat-desc">Data Scientist, ML Engineer, Cloud Architect — step-by-step.</div>
    </div>
    <div class="feature-pill">
        <div class="feat-title">🔍 Explainable AI (XAI)</div>
        <div class="feat-desc">SHAP explanations — know WHY each course is recommended.</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Guest banner
if st.session_state.get("user_role") == "Guest":
    st.markdown("")
    st.info("👋 **Exploring as a guest?** Register to save your chat history, preferences, and track your learning!")
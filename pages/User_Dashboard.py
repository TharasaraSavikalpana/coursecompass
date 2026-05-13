"""
CourseCompass — Full Learner Dashboard
Learning path timeline, skill radar, progress tracking, recommendation history,
achievements, and self-learning model status.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.navigation import hide_default_sidebar, render_sidebar
from utils.auth import initialize_auth_state

st.set_page_config(page_title="My Dashboard — CourseCompass", page_icon="📋", layout="wide")
hide_default_sidebar()
render_sidebar()
initialize_auth_state()
st.session_state.current_page = "My Dashboard"

st.markdown("""
<style>
.dash-header {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.dash-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 16px; padding: 1.3rem; margin-bottom: 1rem;
}
.achievement {
    display: inline-block; padding: 8px 16px;
    background: rgba(139,92,246,0.15); border: 1px solid rgba(139,92,246,0.3);
    border-radius: 12px; margin: 4px; font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────
user = st.session_state.get("current_user", {})
username = user.get("Name", "Learner")

st.markdown(f'<div class="dash-header">📋 Welcome back, {username}!</div>', unsafe_allow_html=True)
st.markdown("Your personalized learning hub — track progress, view recommendations, and monitor your growth.")
st.markdown("---")

# ── Quick Stats ──────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

try:
    from utils.feedback_manager import get_feedback_summary
    feedback = get_feedback_summary()
    total_feedback = feedback.get("total_feedback", 0)
    total_likes = feedback.get("likes", 0)
except Exception:
    total_feedback, total_likes = 0, 0

try:
    from models.online_learner import get_online_learner
    ol = get_online_learner()
    learning_stats = ol.get_learning_stats()
    total_interactions = learning_stats.get("total_interactions", 0)
except Exception:
    total_interactions = 0

with col1:
    st.metric("🎯 Recommendations Received", total_feedback)
with col2:
    st.metric("👍 Courses Liked", total_likes)
with col3:
    st.metric("🔄 Model Interactions", total_interactions)
with col4:
    st.metric("🏆 Achievements", "3")

# ── Tabs ─────────────────────────────────────────────────
tab_path, tab_skills, tab_history, tab_achieve = st.tabs([
    "🛤️ Learning Path", "🎯 Skill Radar", "📜 History", "🏆 Achievements",
])

# ── TAB 1: Learning Path ────────────────────────────────
with tab_path:
    saved_path = st.session_state.get("saved_learning_path")

    if saved_path:
        st.markdown(f"### 🛤️ Your Path: {saved_path.get('target_role', 'Career Goal')}")
        st.markdown(f"*{saved_path.get('summary', '')}*")

        for step in saved_path.get("steps", []):
            course = step.get("recommended_course", {})
            level_colors = {"Beginner": "#22c55e", "Intermediate": "#eab308", "Advanced": "#ef4444"}
            color = level_colors.get(step["level"], "#3b82f6")

            st.markdown(f"""
            <div class="dash-card" style="border-left: 4px solid {color};">
                <strong>Step {step['stage_number']}: {step['stage']}</strong><br>
                📖 {course.get('title', 'Course')} — 🏢 {course.get('platform', '')}<br>
                <span style="color:#94a3b8;">⏱️ {course.get('duration_hours', 0):.0f}h | ⭐ {course.get('rating', 0)}/5 | 💰 {'Free' if course.get('price', 0) == 0 else f"${course.get('price', 0):.0f}"}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No learning path saved yet. Go to 🛤️ Learning Path to build one!")
        if st.button("🛤️ Build Learning Path", type="primary"):
            st.switch_page("pages/Learning_Path.py")

# ── TAB 2: Skill Radar ──────────────────────────────────
with tab_skills:
    st.markdown("### 🎯 Skill Development Radar")
    st.markdown("Estimated skill levels based on your interactions and course completions.")

    profile = st.session_state.get("profile", {})
    subject = profile.get("preferred_subject", profile.get("subject", "Data Science"))

    skill_map = {
        "Data Science": {"Python": 0.7, "Statistics": 0.5, "SQL": 0.6, "Data Viz": 0.4, "ML": 0.3, "Deep Learning": 0.2},
        "Machine Learning": {"Python": 0.8, "Math": 0.6, "TensorFlow": 0.4, "PyTorch": 0.3, "NLP": 0.2, "Computer Vision": 0.2},
        "Web Development": {"HTML/CSS": 0.8, "JavaScript": 0.7, "React": 0.5, "Node.js": 0.4, "SQL": 0.5, "DevOps": 0.2},
        "Cloud Computing": {"AWS": 0.5, "Azure": 0.3, "Docker": 0.4, "Kubernetes": 0.2, "Networking": 0.5, "Security": 0.3},
    }

    skills = skill_map.get(subject, {"Skill A": 0.5, "Skill B": 0.4, "Skill C": 0.3, "Skill D": 0.2, "Skill E": 0.3, "Skill F": 0.4})
    names = list(skills.keys())
    values = list(skills.values())
    values.append(values[0])  # Close the radar
    names.append(names[0])

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values, theta=names, fill="toself",
        name="Current Level",
        line=dict(color="#3b82f6", width=2),
        fillcolor="rgba(59,130,246,0.2)",
    ))
    # Target level
    target = [min(v + 0.3, 1.0) for v in values]
    fig.add_trace(go.Scatterpolar(
        r=target, theta=names, fill="toself",
        name="Target Level",
        line=dict(color="#22c55e", width=2, dash="dash"),
        fillcolor="rgba(34,197,94,0.1)",
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
            bgcolor="rgba(0,0,0,0)",
        ),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"), height=450,
        title=f"Skill Radar — {subject}",
    )
    st.plotly_chart(fig, use_container_width=True)

# ── TAB 3: History ───────────────────────────────────────
with tab_history:
    st.markdown("### 📜 Recommendation & Feedback History")

    try:
        from utils.feedback_manager import get_feedback_summary
        summary = get_feedback_summary()

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### 👍 Most Liked Courses")
            liked = summary.get("most_liked_courses", pd.Series())
            if not liked.empty:
                for course, count in liked.items():
                    st.markdown(f"- **{course}** ({count} likes)")
            else:
                st.info("No likes recorded yet.")

        with col_r:
            st.markdown("#### 👎 Not Interested")
            disliked = summary.get("most_disliked_courses", pd.Series())
            if not disliked.empty:
                for course, count in disliked.items():
                    st.markdown(f"- {course} ({count})")
            else:
                st.info("No negative feedback yet.")
    except Exception:
        st.info("History will appear as you interact with recommendations.")

# ── TAB 4: Achievements ─────────────────────────────────
with tab_achieve:
    st.markdown("### 🏆 Learning Achievements")

    achievements = [
        {"name": "🚀 First Steps", "desc": "Set up your learning profile", "earned": True},
        {"name": "📊 Data Explorer", "desc": "Explored the course catalog", "earned": True},
        {"name": "🎯 First Recommendation", "desc": "Received your first recommendations", "earned": total_feedback > 0},
        {"name": "👍 Feedback Champion", "desc": "Provided 10+ feedback signals", "earned": total_feedback >= 10},
        {"name": "🛤️ Path Builder", "desc": "Created a learning path", "earned": st.session_state.get("saved_learning_path") is not None},
        {"name": "🧠 AI Conversationalist", "desc": "Had 5+ conversations with AI Agent", "earned": len(st.session_state.get("chat_history", [])) >= 10},
        {"name": "📈 Growth Mindset", "desc": "Enrolled in a stretch-level course", "earned": False},
        {"name": "🏅 Master Learner", "desc": "Completed 5+ recommended courses", "earned": False},
    ]

    earned = sum(1 for a in achievements if a["earned"])
    st.progress(earned / len(achievements))
    st.markdown(f"**{earned}/{len(achievements)} achievements unlocked**")

    for ach in achievements:
        status = "✅" if ach["earned"] else "🔒"
        opacity = "1.0" if ach["earned"] else "0.4"
        st.markdown(f"""
        <div class="achievement" style="opacity:{opacity};">
            {status} <strong>{ach['name']}</strong> — {ach['desc']}
        </div>
        """, unsafe_allow_html=True)

# ── Bottom Actions ───────────────────────────────────────
st.markdown("---")
col_a, col_b, col_c = st.columns(3)
with col_a:
    if st.button("🎯 Get New Recommendations", use_container_width=True, type="primary"):
        st.switch_page("pages/Recommendations.py")
with col_b:
    if st.button("🛤️ Build Learning Path", use_container_width=True):
        st.switch_page("pages/Learning_Path.py")
with col_c:
    if st.button("🔍 Explore Courses", use_container_width=True):
        st.switch_page("pages/Course_Explorer.py")

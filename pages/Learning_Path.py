"""
CourseCompass — Learning Path Builder
AI-powered career-oriented course sequence planning.
"""

import streamlit as st
import plotly.graph_objects as go
from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="Learning Path — CourseCompass", page_icon="🛤️", layout="wide")
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "Learning Path"

# ── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
.path-header {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}
.step-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    transition: all 0.3s ease;
}
.step-card:hover {
    border-color: rgba(59,130,246,0.5);
    box-shadow: 0 8px 25px rgba(59,130,246,0.1);
}
.step-number {
    display: inline-block;
    background: linear-gradient(135deg, #3b82f6, #6366f1);
    color: white;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    text-align: center;
    line-height: 36px;
    font-weight: 800;
    margin-right: 10px;
}
.step-level {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 600;
}
.level-beginner { background: rgba(34,197,94,0.2); color: #22c55e; }
.level-intermediate { background: rgba(234,179,8,0.2); color: #eab308; }
.level-advanced { background: rgba(239,68,68,0.2); color: #ef4444; }
.path-summary {
    background: linear-gradient(135deg, rgba(59,130,246,0.1), rgba(139,92,246,0.1));
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 16px;
    padding: 1.5rem;
}
.connector {
    text-align: center;
    color: #6366f1;
    font-size: 1.5rem;
    margin: 0.3rem 0;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="path-header">🛤️ AI Learning Path Builder</div>', unsafe_allow_html=True)
st.markdown("Tell us your career goal — we'll build a personalized curriculum with the best courses across platforms.")

st.markdown("---")

# ── Path Configuration ───────────────────────────────────
col1, col2, col3 = st.columns(3)

from models.learning_path import LearningPathGenerator

with col1:
    target_role = st.selectbox(
        "🎯 Target Career Role",
        LearningPathGenerator.get_available_roles(),
        index=0,
    )

with col2:
    current_level = st.selectbox(
        "📊 Your Current Level",
        ["Beginner", "Intermediate", "Advanced"],
        index=0,
    )

with col3:
    weekly_hours = st.slider("⏱️ Weekly Study Hours", 2, 40, 10)

generate_btn = st.button("🚀 Generate My Learning Path", type="primary", use_container_width=True)

if generate_btn or st.session_state.get("learning_path_generated"):
    with st.spinner("🧠 AI is building your personalized curriculum..."):
        try:
            from utils.data_loader import load_courses
            courses_df = load_courses()
            generator = LearningPathGenerator(courses_df)
            path = generator.generate(
                target_role=target_role,
                current_level=current_level,
                weekly_hours=weekly_hours,
            )
            st.session_state["learning_path_generated"] = True
            st.session_state["current_learning_path"] = path
        except Exception as e:
            st.error(f"Error generating path: {e}")
            path = None

    if path and path.get("steps"):
        # ── Summary Metrics ──────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Path Summary")

        st.markdown(f'<div class="path-summary">{path["summary"]}</div>', unsafe_allow_html=True)
        st.markdown("")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Steps", path["total_steps"])
        with c2:
            st.metric("Total Hours", f"{path['total_hours']:.0f}h")
        with c3:
            st.metric("Est. Duration", f"{path['estimated_months']:.1f} months")
        with c4:
            cost = path['total_cost']
            st.metric("Est. Cost", "Free" if cost == 0 else f"${cost:.0f}")

        # ── Visual Timeline ──────────────────────────────
        st.markdown("---")
        st.markdown("### 🗺️ Your Learning Journey")

        # Plotly timeline
        fig = go.Figure()

        stages = [s["stage"] for s in path["steps"]]
        levels = [s["level"] for s in path["steps"]]
        hours = [s["recommended_course"]["duration_hours"] for s in path["steps"]]
        titles = [s["recommended_course"]["title"][:40] for s in path["steps"]]

        level_colors = {"Beginner": "#22c55e", "Intermediate": "#eab308", "Advanced": "#ef4444"}
        colors = [level_colors.get(l, "#3b82f6") for l in levels]

        fig.add_trace(go.Bar(
            x=stages,
            y=hours,
            marker_color=colors,
            text=titles,
            textposition="inside",
            hovertemplate="<b>%{x}</b><br>Course: %{text}<br>Duration: %{y}h<extra></extra>",
        ))

        fig.update_layout(
            title=f"Learning Path: {target_role}",
            xaxis_title="Stage",
            yaxis_title="Duration (hours)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            showlegend=False,
            height=350,
        )

        st.plotly_chart(fig, use_container_width=True)

        # ── Step-by-Step Cards ───────────────────────────
        st.markdown("### 📚 Course Details (Step by Step)")

        for i, step in enumerate(path["steps"]):
            course = step["recommended_course"]
            level_class = f"level-{step['level'].lower()}"

            st.markdown(f"""
            <div class="step-card">
                <div>
                    <span class="step-number">{step['stage_number']}</span>
                    <strong style="font-size:1.1rem;">{step['stage']}</strong>
                    <span class="step-level {level_class}">{step['level']}</span>
                </div>
                <div style="margin-top:1rem;">
                    <strong>📖 {course['title']}</strong><br>
                    <span style="color:#94a3b8;">
                        🏢 {course['platform']} &nbsp;|&nbsp;
                        ⭐ {course['rating']}/5 &nbsp;|&nbsp;
                        ⏱️ {course['duration_hours']:.0f}h &nbsp;|&nbsp;
                        💰 {'Free' if course['price'] == 0 else f"${course['price']:.0f}"}
                    </span><br>
                    <span style="color:#94a3b8;">🎯 Skills: {', '.join(step['skills_covered'])}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if course.get("url"):
                st.markdown(f"[🔗 View on {course['platform']}]({course['url']})")

            if i < len(path["steps"]) - 1:
                st.markdown('<div class="connector">⬇️</div>', unsafe_allow_html=True)

        # ── Save to Dashboard ────────────────────────────
        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("💾 Save to My Dashboard", use_container_width=True, type="primary"):
                st.session_state["saved_learning_path"] = path
                st.success("✅ Learning path saved to your dashboard!")
        with col_b:
            if st.button("🎯 Get Recommendations for Step 1", use_container_width=True):
                first_step = path["steps"][0]
                st.session_state["profile"] = {
                    "preferred_subject": first_step["recommended_course"].get("subject", target_role),
                    "preferred_level": first_step["level"],
                    "weekly_hours": weekly_hours,
                    "primary_goal": "Career change",
                    "learner_id": None,
                }
                st.switch_page("pages/Recommendations.py")

    elif path:
        st.warning("No courses found matching your criteria. Try a different role or level.")
else:
    # Show available career paths
    st.markdown("### 🎯 Available Career Paths")

    roles = LearningPathGenerator.get_available_roles()
    role_emojis = {
        "Data Scientist": "📊", "ML Engineer": "🤖", "Web Developer": "🌐",
        "Cloud Architect": "☁️", "Cybersecurity Analyst": "🔒",
        "Mobile Developer": "📱", "Data Analyst": "📈", "Business Analyst": "💼",
    }

    cols = st.columns(4)
    for i, role in enumerate(roles):
        with cols[i % 4]:
            emoji = role_emojis.get(role, "🎯")
            st.markdown(f"""
            <div class="step-card" style="text-align:center; cursor:pointer;">
                <div style="font-size:2rem;">{emoji}</div>
                <strong>{role}</strong>
            </div>
            """, unsafe_allow_html=True)

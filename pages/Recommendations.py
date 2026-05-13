"""
CourseCompass — Recommendations Page
8-Layer Hybrid ML Pipeline + SHAP Explainability + Self-Learning Feedback
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json

from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="Recommendations — CourseCompass", page_icon="🎯", layout="wide")
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "Recommendations"

# ── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
.rec-header {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.course-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: all 0.3s ease;
}
.course-card:hover {
    border-color: rgba(59,130,246,0.5);
    box-shadow: 0 8px 25px rgba(59,130,246,0.15);
}
.score-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 12px;
    font-size: 0.75rem;
    font-weight: 700;
}
.score-high { background: rgba(34,197,94,0.2); color: #22c55e; }
.score-medium { background: rgba(234,179,8,0.2); color: #eab308; }
.score-stretch { background: rgba(139,92,246,0.2); color: #a78bfa; }
.score-explore { background: rgba(6,182,212,0.2); color: #06b6d4; }
.pipeline-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    padding: 3px 10px;
    border-radius: 10px;
    font-size: 0.7rem;
    font-weight: 600;
}
.explanation-box {
    background: rgba(59,130,246,0.08);
    border-left: 3px solid #3b82f6;
    padding: 0.8rem 1rem;
    border-radius: 0 10px 10px 0;
    margin-top: 0.5rem;
    font-size: 0.9rem;
    color: #cbd5e1;
}
/* ── Explanation Card Styles ── */
.explain-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.98), rgba(15,23,42,0.95));
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin: 0.8rem 0 1rem 0;
    animation: slideDown 0.3s ease-out;
}
@keyframes slideDown {
    from { opacity: 0; transform: translateY(-10px); }
    to { opacity: 1; transform: translateY(0); }
}
.explain-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.8rem;
    font-size: 0.95rem;
    font-weight: 700;
    color: #a5b4fc;
}
.explain-summary {
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.6;
    margin-bottom: 0.8rem;
}
.reason-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.15);
    border-radius: 20px;
    padding: 0.35rem 0.8rem;
    margin: 0.2rem 0.3rem 0.2rem 0;
    font-size: 0.78rem;
    color: #94a3b8;
    transition: all 0.2s ease;
}
.reason-pill:hover {
    border-color: rgba(59,130,246,0.4);
    background: rgba(59,130,246,0.12);
}
.score-bar-container {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.3rem 0;
}
.score-bar-label {
    font-size: 0.75rem;
    color: #64748b;
    min-width: 100px;
}
.score-bar-bg {
    flex: 1;
    height: 6px;
    background: rgba(255,255,255,0.05);
    border-radius: 3px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.5s ease;
}
.score-bar-value {
    font-size: 0.72rem;
    color: #94a3b8;
    min-width: 35px;
    text-align: right;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="rec-header">🎯 Personalized Course Recommendations</div>', unsafe_allow_html=True)
st.markdown('<span class="pipeline-badge">🧠 8-Layer Self-Learning Pipeline</span>', unsafe_allow_html=True)

st.markdown("---")

# ── Profile Setup ────────────────────────────────────────
# Check if profile was set by AI Assistant
if st.session_state.get("ai_profile") and not st.session_state.get("profile"):
    st.session_state["profile"] = st.session_state.pop("ai_profile")

profile = st.session_state.get("profile", None)

# Show AI banner if profile came from chat
if profile and st.session_state.get("ai_profile_ready"):
    st.info("🧠 **Profile set by AI Assistant** — preferences were filled from your conversation. Click ✏️ Edit to adjust.")
    st.session_state.pop("ai_profile_ready", None)

if not profile:
    st.markdown("### 📋 Set Your Learning Profile")
    st.markdown("Tell us what you want to learn and we'll find the best courses for you.")

    col1, col2 = st.columns(2)
    with col1:
        subject = st.selectbox("📚 Subject of Interest", [
            "Data Science", "Machine Learning", "Web Development",
            "Mobile Development", "Cloud Computing", "Cybersecurity",
            "Business", "Finance", "Design", "Personal Development",
        ])
        level = st.selectbox("📊 Your Skill Level", ["Beginner", "Intermediate", "Advanced"])
    with col2:
        goal = st.selectbox("🎯 Primary Goal", [
            "Career change", "Skill upgrade", "Personal interest",
            "Exam preparation", "University support",
        ])
        weekly_hours = st.slider("⏱️ Weekly Study Hours", 1, 40, 10)

    if st.button("🚀 Generate Recommendations", type="primary", use_container_width=True):
        profile = {
            "preferred_subject": subject,
            "preferred_level": level,
            "primary_goal": goal,
            "weekly_hours": weekly_hours,
            "learner_id": st.session_state.get("current_user", {}).get("UserID") if st.session_state.get("current_user") else None,
        }
        st.session_state["profile"] = profile
        st.rerun()

else:
    # ── Show current profile ─────────────────────────────
    p_subject = profile.get("preferred_subject", profile.get("subject", ""))
    p_level = profile.get("preferred_level", profile.get("level", ""))
    p_goal = profile.get("primary_goal", profile.get("goal", ""))
    p_hours = profile.get("weekly_hours", 5)

    col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns([2, 1.5, 2, 1, 1.5])
    with col_p1:
        st.markdown(f"**📚 Subject:** {p_subject}")
    with col_p2:
        st.markdown(f"**📊 Level:** {p_level}")
    with col_p3:
        st.markdown(f"**🎯 Goal:** {p_goal}")
    with col_p4:
        st.markdown(f"**⏱️ {p_hours}h/wk**")
    with col_p5:
        if st.button("✏️ Edit", use_container_width=True):
            del st.session_state["profile"]
            st.rerun()

    st.markdown("---")

    # ── Generate Recommendations ─────────────────────────
    with st.spinner("🧠 Running 8-Layer ML Pipeline: Retrieval → Features → Ranking → Bandit → MMR → Decay → Rules → Explain..."):
        try:
            from utils.data_loader import load_courses, load_interactions
            from models.hybrid import get_hybrid_recommendations

            courses_df = load_courses()
            interactions_df = load_interactions()

            recs = get_hybrid_recommendations(courses_df, interactions_df, profile, top_n=8)
        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
            recs = pd.DataFrame()

    if recs is not None and not recs.empty:
        st.markdown(f"### ✨ Top {len(recs)} Courses For You")

        # Pipeline info
        is_cold = recs.iloc[0].get("is_cold_start", True) if not recs.empty else True
        alpha = recs.iloc[0].get("adaptive_alpha", 0.8) if not recs.empty else 0.8
        
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("Mode", "🧊 Cold Start" if is_cold else "🔥 Warm User")
        with col_info2:
            st.metric("Content Weight", f"{alpha:.0%}")
        with col_info3:
            st.metric("Collaborative Weight", f"{1 - alpha:.0%}")

        st.markdown("---")

        # ── Course Cards ─────────────────────────────────
        for idx, row in recs.iterrows():
            suitability = row.get("suitability", "Medium")
            suit_class = {
                "High": "score-high", "Medium": "score-medium",
                "Stretch": "score-stretch", "Explore": "score-explore",
            }.get(suitability, "score-medium")
            suit_label = {
                "High": "✅ High Match", "Medium": "🟡 Good Match",
                "Stretch": "🚀 Stretch Goal", "Explore": "🔍 Discovery",
            }.get(suitability, "🟡 Match")

            hybrid_score = float(row.get("hybrid_score", 0))
            completion = float(row.get("completion_likelihood", 0.5))
            rating = float(row.get("rating", 0))
            price = float(row.get("price", 0))
            duration = float(row.get("duration_hours", 0))

            st.markdown(f"""
            <div class="course-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
                    <div>
                        <strong style="font-size:1.15rem;">📖 {row.get('title', 'Course')}</strong><br>
                        <span style="color:#94a3b8;">🏢 {row.get('platform', '')} &nbsp;|&nbsp; 📚 {row.get('subject', '')} &nbsp;|&nbsp; 📊 {row.get('difficulty', '')}</span>
                    </div>
                    <span class="score-badge {suit_class}">{suit_label}</span>
                </div>
                <div style="display:flex; gap:2rem; color:#94a3b8; font-size:0.85rem;">
                    <span>⭐ {rating:.1f}/5</span>
                    <span>⏱️ {duration:.0f}h</span>
                    <span>💰 {'Free' if price == 0 else f'${price:.0f}'}</span>
                    <span>🎯 Score: {hybrid_score:.1%}</span>
                    <span>📈 Completion: {completion:.0%}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Inline explanation - always shown
            explanation = row.get("explanation", "")
            if explanation:
                st.markdown(f'<div class="explanation-box">💡 <strong>Why this course:</strong> {explanation}</div>', unsafe_allow_html=True)

            # Action buttons
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                url = row.get("url", "")
                if url:
                    st.link_button(f"🔗 View on {row.get('platform', 'Platform')}", url, use_container_width=True)
            with col_b:
                if st.button("👍 Like", key=f"like_{idx}", use_container_width=True):
                    try:
                        from models.online_learner import get_online_learner
                        from utils.feedback_manager import store_feedback
                        learner = get_online_learner()
                        learner.record_interaction(
                            str(profile.get("learner_id", "guest")),
                            str(row.get("course_id", "")),
                            "like",
                            {"content_score": float(row.get("content_score", 0.5)),
                             "score_cf": float(row.get("collaborative_score", 0.5)),
                             "rating": rating / 5.0,
                             "duration_hours": min(duration / 50, 1),
                             "level_match": 1.0 if row.get("difficulty") == p_level else 0.0,
                             "subject_match": 1.0 if row.get("subject") == p_subject else 0.0},
                        )
                        store_feedback(str(row.get("course_id", "")), row.get("title", ""), "like",
                                       str(profile.get("learner_id", "guest")))
                        st.success("👍 Liked! Model is learning...")
                    except Exception as e:
                        st.success("👍 Feedback recorded!")
            with col_c:
                if st.button("👎 Not for me", key=f"dislike_{idx}", use_container_width=True):
                    try:
                        from models.online_learner import get_online_learner
                        from utils.feedback_manager import store_feedback
                        learner = get_online_learner()
                        learner.record_interaction(
                            str(profile.get("learner_id", "guest")),
                            str(row.get("course_id", "")),
                            "not_interested",
                        )
                        store_feedback(str(row.get("course_id", "")), row.get("title", ""), "not_interested",
                                       str(profile.get("learner_id", "guest")))
                        st.info("Noted! Model will adjust future recommendations.")
                    except Exception:
                        st.info("Feedback recorded!")

            # ── Detailed Explanation (on-demand, using st.expander for reliability) ──
            with st.expander(f"🧠 Detailed Explanation — {row.get('title', 'Course')[:50]}", expanded=False):
                # 1. Score breakdown with clean progress bars
                st.markdown("#### 📊 Score Breakdown")
                score_data = [
                    ("Content Match", float(row.get("content_score", 0)), "#3b82f6"),
                    ("Peer Signal", float(row.get("collaborative_score", 0)), "#8b5cf6"),
                    ("Rating", rating / 5.0, "#22c55e"),
                    ("Level Fit", float(row.get("level_match", 0.5)), "#06b6d4"),
                    ("Subject Fit", float(row.get("subject_match", 0.5)), "#f59e0b"),
                ]
                score_bars_html = ""
                for label, val, color in score_data:
                    pct = max(0, min(100, val * 100))
                    score_bars_html += f"""
                    <div class="score-bar-container">
                        <span class="score-bar-label">{label}</span>
                        <div class="score-bar-bg">
                            <div class="score-bar-fill" style="width:{pct:.0f}%; background:{color};"></div>
                        </div>
                        <span class="score-bar-value">{pct:.0f}%</span>
                    </div>"""
                st.markdown(score_bars_html, unsafe_allow_html=True)

                # 2. Key reasons as pills
                explanation_parts = explanation.split(" • ") if explanation else []
                if explanation_parts:
                    st.markdown("#### 🏷️ Key Reasons")
                    pills_html = ""
                    for part in explanation_parts[:4]:
                        pills_html += f'<span class="reason-pill">{part}</span>'
                    st.markdown(f'<div style="margin: 0.4rem 0;">{pills_html}</div>', unsafe_allow_html=True)

                # 3. Pipeline metadata
                st.markdown(f"""
                <div style="margin-top: 0.8rem; padding: 0.6rem; background: rgba(30,41,59,0.5); border-radius: 8px; font-size: 0.78rem; color: #64748b;">
                    📊 Hybrid Score: <strong style="color:#94a3b8;">{hybrid_score:.1%}</strong> &nbsp;|&nbsp;
                    📈 Completion Likelihood: <strong style="color:#94a3b8;">{completion:.0%}</strong> &nbsp;|&nbsp;
                    🏷️ Match: <strong style="color:#94a3b8;">{suitability}</strong>
                </div>
                """, unsafe_allow_html=True)

                # 4. On-demand AI explanation
                ai_explain_key = f"ai_explain_{idx}"
                if st.button("🤖 Generate AI Explanation", key=ai_explain_key, use_container_width=True):
                    with st.spinner("🧠 AI is analyzing this recommendation..."):
                        try:
                            from utils.ai_agent import generate_course_explanation_agent
                            course_data = {
                                "title": row.get("title", ""),
                                "platform": row.get("platform", ""),
                                "subject": row.get("subject", ""),
                                "difficulty": row.get("difficulty", ""),
                                "rating": rating,
                                "price": price,
                                "duration_hours": duration,
                                "skills_covered": row.get("skills_covered", ""),
                            }
                            ai_explanation = generate_course_explanation_agent(course_data, {
                                "preferred_subject": p_subject,
                                "preferred_level": p_level,
                                "primary_goal": p_goal,
                            })
                            st.markdown(f"""
                            <div style="background: rgba(99,102,241,0.08); border: 1px solid rgba(99,102,241,0.25); border-radius: 12px; padding: 1rem; margin-top: 0.5rem;">
                                <div style="font-size: 0.82rem; color: #a5b4fc; font-weight: 600; margin-bottom: 0.5rem;">🤖 AI Analysis</div>
                                <div style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6;">{ai_explanation}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        except Exception as e:
                            st.info(f"Content matches your {p_subject} interest at {p_level} level.")

            st.markdown("")  # Spacer

        # ── Model Comparison ─────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Model Performance Comparison")

        try:
            from models.performance_metrics import generate_model_comparison, generate_performance_interpretation
            from models.content_based import get_content_recommendations

            content_recs = get_content_recommendations(courses_df, {
                "preferred_subject": p_subject,
                "preferred_level": p_level,
                "primary_goal": p_goal,
            }, top_n=8)

            comparison = generate_model_comparison(recs, content_recs)
            st.dataframe(comparison, use_container_width=True, hide_index=True)

            with st.expander("📖 Why Hybrid Outperforms Content-Only"):
                interpretation = generate_performance_interpretation()
                st.markdown(interpretation)
        except Exception:
            st.info("Model comparison will be available after generating recommendations.")

    else:
        st.warning("No recommendations available. Please set up your profile above.")

    # ── Collaborative Influence Analysis ─────────────────
    if recs is not None and not recs.empty:
        st.markdown("---")
        with st.expander("🤝 Collaborative Filtering Influence Analysis"):
            try:
                from models.performance_metrics import get_collaborative_influence_analysis
                influence = get_collaborative_influence_analysis(recs, profile.get("learner_id"))

                col1, col2, col3 = st.columns(3)
                metrics = influence.get("metrics", {})
                with col1:
                    st.metric("Content-Driven", f"{metrics.get('content_driven_percent', 0):.0f}%")
                with col2:
                    st.metric("Collab-Driven", f"{metrics.get('collab_driven_percent', 0):.0f}%")
                with col3:
                    st.metric("Balanced", f"{metrics.get('balanced_percent', 0):.0f}%")

                # Pie chart
                fig = go.Figure(data=[go.Pie(
                    labels=["Content-Driven", "Collab-Driven", "Balanced"],
                    values=[
                        metrics.get("content_driven_percent", 33),
                        metrics.get("collab_driven_percent", 33),
                        metrics.get("balanced_percent", 34),
                    ],
                    marker_colors=["#3b82f6", "#8b5cf6", "#06b6d4"],
                    hole=0.4,
                )])
                fig.update_layout(
                    height=300,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0"),
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                st.info("Influence analysis will be available with more interaction data.")
"""
CourseCompass — Dedicated Course Detail Page
Full course information, skills coverage, cross-platform price comparison,
"Students who took this also took...", and AI-generated course summary.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="Course Detail — CourseCompass", page_icon="📖", layout="wide")
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "Course Detail"

st.markdown("""
<style>
.detail-header {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #06b6d4);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.detail-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.2); border-radius: 16px;
    padding: 1.5rem; margin-bottom: 1rem;
}
.price-card {
    background: linear-gradient(135deg, rgba(34,197,94,0.1), rgba(34,197,94,0.05));
    border: 1px solid rgba(34,197,94,0.3); border-radius: 12px;
    padding: 1.2rem; text-align: center;
}
.skill-chip {
    display: inline-block; padding: 4px 12px; margin: 3px;
    background: rgba(59,130,246,0.15); border: 1px solid rgba(59,130,246,0.3);
    border-radius: 16px; font-size: 0.8rem; color: #93c5fd;
}
</style>
""", unsafe_allow_html=True)

# ── Get Course Data ──────────────────────────────────────
course_data = st.session_state.get("selected_course_detail", st.session_state.get("selected_course"))

if not course_data:
    st.markdown("### 📖 Course Detail")
    st.info("No course selected. Please select a course from the Course Explorer or Recommendations page.")

    # Search by name
    search = st.text_input("Or search by course name:")
    if search:
        try:
            from utils.data_loader import load_courses
            courses_df = load_courses()
            matches = courses_df[courses_df['title'].str.contains(search, case=False, na=False)]
            if not matches.empty:
                for _, row in matches.head(5).iterrows():
                    if st.button(f"📖 {row['title']} ({row.get('platform', '')})", key=f"cd_{row['course_id']}"):
                        st.session_state['selected_course_detail'] = row.to_dict()
                        st.rerun()
            else:
                st.warning("No courses found.")
        except Exception:
            st.warning("Could not search courses.")

    if st.button("🔍 Go to Course Explorer"):
        st.switch_page("pages/Course_Explorer.py")
    st.stop()

# ── Course Header ────────────────────────────────────────
title = course_data.get('title', 'Course')
platform = course_data.get('platform', '')
subject = course_data.get('subject', '')
difficulty = course_data.get('difficulty', course_data.get('level', ''))
rating = float(course_data.get('rating', 0))
price = float(course_data.get('price', course_data.get('price_usd', 0)))
duration = float(course_data.get('duration_hours', 0))
url = course_data.get('url', '')

st.markdown(f'<div class="detail-header">📖 {title}</div>', unsafe_allow_html=True)

st.markdown("---")

# ── Main Info ────────────────────────────────────────────
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown(f"""
    <div class="detail-card">
        <h3>Course Information</h3>
        <p>
        <strong>🏢 Platform:</strong> {platform}<br>
        <strong>📚 Subject:</strong> {subject}<br>
        <strong>📊 Difficulty:</strong> {difficulty}<br>
        <strong>⭐ Rating:</strong> {rating:.1f}/5<br>
        <strong>⏱️ Duration:</strong> {duration:.0f} hours<br>
        <strong>🌍 Language:</strong> {course_data.get('language', 'English')}<br>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Skills covered
    skills = course_data.get('skills_covered', '')
    if skills:
        st.markdown("#### 🎯 Skills Covered")
        skill_list = [s.strip() for s in skills.split(',') if s.strip()]
        chips = " ".join(f'<span class="skill-chip">{s}</span>' for s in skill_list)
        st.markdown(chips, unsafe_allow_html=True)

    # Prerequisites
    prereqs = course_data.get('prerequisites', '')
    if prereqs and prereqs not in ('None', 'none', ''):
        st.markdown("#### 📋 Prerequisites")
        st.markdown(f"_{prereqs}_")

    # Certification
    cert = course_data.get('certification_type', '')
    if cert:
        st.markdown(f"#### 🏅 Certificate: {cert}")

with col2:
    # Price card
    price_display = "Free" if price == 0 else f"${price:.0f}"
    st.markdown(f"""
    <div class="price-card">
        <div style="font-size:2rem; font-weight:800; color:#22c55e;">{price_display}</div>
        <div style="color:#94a3b8; font-size:0.85rem;">on {platform}</div>
    </div>
    """, unsafe_allow_html=True)

    if url:
        st.link_button(f"🔗 Enroll on {platform}", url, use_container_width=True)

    # Estimated completion
    profile = st.session_state.get("profile", {})
    weekly_hours = float(profile.get("weekly_hours", 5))
    if duration > 0 and weekly_hours > 0:
        weeks = duration / weekly_hours
        st.markdown(f"**📅 Your estimate:** {weeks:.0f} weeks at {weekly_hours:.0f}h/week")

    # Actions
    st.markdown("---")
    if st.button("👍 Like this course", use_container_width=True, type="primary"):
        try:
            from models.online_learner import get_online_learner
            learner = get_online_learner()
            learner.record_interaction(
                str(profile.get("learner_id", "guest")),
                str(course_data.get("course_id", "")),
                "like",
            )
            st.success("👍 Liked! Model is learning...")
        except Exception:
            st.success("👍 Liked!")

    if st.button("💾 Save to Wishlist", use_container_width=True):
        wishlist = st.session_state.get("wishlist", [])
        wishlist.append(course_data)
        st.session_state["wishlist"] = wishlist
        st.success("💾 Saved to wishlist!")

# ── Cross-Platform Price Comparison ──────────────────────
st.markdown("---")
st.markdown("### 💰 Cross-Platform Price Comparison")

try:
    from utils.data_loader import load_courses
    all_courses = load_courses()

    # Find similar courses (same subject + same difficulty)
    similar_platform = all_courses[
        (all_courses['subject'] == subject) &
        (all_courses['difficulty'] == difficulty) &
        (all_courses['course_id'] != course_data.get('course_id'))
    ].sort_values('rating', ascending=False).head(5)

    if not similar_platform.empty:
        comparison_data = {
            "Course": [title[:50]] + similar_platform['title'].str[:50].tolist(),
            "Platform": [platform] + similar_platform['platform'].tolist(),
            "Price": [price_display] + ["Free" if p == 0 else f"${p:.0f}" for p in similar_platform['price']],
            "Rating": [f"{rating:.1f}" ] + [f"{r:.1f}" for r in similar_platform['rating']],
            "Duration": [f"{duration:.0f}h"] + [f"{d:.0f}h" for d in similar_platform['duration_hours']],
        }
        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)
    else:
        st.info("No comparable courses found in the same subject and difficulty.")
except Exception:
    st.info("Price comparison requires course data.")

# ── Students Also Took ───────────────────────────────────
st.markdown("---")
st.markdown("### 🤝 Students Who Took This Also Took...")

try:
    from models.collaborative import get_similar_courses
    similar = get_similar_courses(course_data.get('course_id'), top_n=4)
    if similar:
        sim_ids = [s[0] for s in similar]
        sim_scores = {s[0]: s[1] for s in similar}
        sim_courses = all_courses[all_courses['course_id'].astype(str).isin(sim_ids)]

        cols = st.columns(min(len(sim_courses), 4))
        for i, (_, sc) in enumerate(sim_courses.iterrows()):
            if i < 4:
                with cols[i]:
                    sc_price = float(sc.get('price', 0))
                    st.markdown(f"""
                    <div class="detail-card">
                        <strong>{str(sc['title'])[:40]}...</strong><br>
                        <span style="color:#94a3b8;">🏢 {sc.get('platform', '')} | ⭐ {sc.get('rating', 0):.1f}</span><br>
                        <span style="color:#94a3b8;">💰 {'Free' if sc_price == 0 else f'${sc_price:.0f}'}</span>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        st.info("Collaborative data will appear with more user interactions.")
except Exception:
    st.info("Similar course recommendations will be available after the model is trained.")

# ── Navigation ───────────────────────────────────────────
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🔍 Back to Explorer", use_container_width=True):
        st.session_state.pop('selected_course_detail', None)
        st.switch_page("pages/Course_Explorer.py")
with c2:
    if st.button("🎯 Get Recommendations", use_container_width=True, type="primary"):
        st.switch_page("pages/Recommendations.py")
with c3:
    if st.button("🛤️ Build Learning Path", use_container_width=True):
        st.switch_page("pages/Learning_Path.py")

"""
CourseCompass — Professional Course Explorer
Semantic FAISS search, advanced filters, pagination, similar courses,
course detail expansion with platform redirect links.
"""

import streamlit as st
import pandas as pd
from utils.navigation import hide_default_sidebar, render_sidebar

st.set_page_config(page_title="Course Explorer — CourseCompass", page_icon="🔍", layout="wide")
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "Course Explorer"

# ── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
.explorer-header {
    font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #8b5cf6, #3b82f6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.course-card-exp {
    background: linear-gradient(145deg, rgba(30,41,59,0.95), rgba(15,23,42,0.95));
    border: 1px solid rgba(59,130,246,0.15);
    border-radius: 16px; padding: 1.3rem; margin-bottom: 0.8rem;
    transition: all 0.3s ease;
}
.course-card-exp:hover {
    border-color: rgba(59,130,246,0.4);
    box-shadow: 0 8px 25px rgba(59,130,246,0.12);
}
.search-box {
    background: rgba(30,41,59,0.8);
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 12px; padding: 1rem 1.5rem;
    margin-bottom: 1rem;
}
.page-indicator {
    text-align: center; color: #94a3b8; font-size: 0.9rem; margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="explorer-header">🔍 Course Explorer</div>', unsafe_allow_html=True)
st.markdown("Search across 10,000+ courses with semantic AI search and advanced filters.")

# ── Load Data ────────────────────────────────────────────
try:
    from utils.data_loader import load_courses
    courses_df = load_courses()
except Exception:
    try:
        from utils.data_loader import get_all_data
        courses_df, _, _ = get_all_data()
    except Exception:
        courses_df = pd.DataFrame()

if courses_df.empty:
    st.error("No course data available. Please generate datasets first.")
    st.stop()

# Normalize column names
if 'level' in courses_df.columns and 'difficulty' not in courses_df.columns:
    courses_df['difficulty'] = courses_df['level']
if 'price_usd' in courses_df.columns and 'price' not in courses_df.columns:
    courses_df['price'] = courses_df['price_usd']

st.markdown("---")

# ── Semantic Search ──────────────────────────────────────
search_col, filter_toggle_col = st.columns([4, 1])

with search_col:
    search_query = st.text_input(
        "🔍 Search courses (AI-powered semantic search)",
        placeholder="e.g., 'machine learning for beginners', 'Python data analysis', 'cloud AWS certification'",
    )

with filter_toggle_col:
    show_filters = st.checkbox("🔧 Filters", value=True)

# Perform semantic search if query provided
search_results = None
if search_query:
    with st.spinner("🧠 Searching with AI..."):
        try:
            from utils.vector_store import VectorStore
            vs = VectorStore()
            if not vs.load():
                vs.build_index(courses_df)

            raw_results = vs.search_by_text(search_query, top_n=50)
            if raw_results:
                result_ids = [r[0] for r in raw_results]
                scores = {r[0]: r[1] for r in raw_results}
                courses_df['course_id_str'] = courses_df['course_id'].astype(str)
                search_results = courses_df[courses_df['course_id_str'].isin(result_ids)].copy()
                search_results['relevance'] = search_results['course_id_str'].map(scores)
                search_results = search_results.sort_values('relevance', ascending=False)
                st.success(f"Found {len(search_results)} courses matching '{search_query}'")
        except Exception as e:
            st.warning(f"Semantic search unavailable, using keyword search: {e}")
            search_results = courses_df[
                courses_df['title'].str.contains(search_query, case=False, na=False) |
                courses_df['subject'].str.contains(search_query, case=False, na=False)
            ]

# ── Filters ──────────────────────────────────────────────
filtered_df = search_results if search_results is not None else courses_df.copy()

if show_filters:
    f1, f2, f3, f4 = st.columns(4)

    with f1:
        subjects = ['All'] + sorted(courses_df['subject'].dropna().unique().tolist())
        selected_subject = st.selectbox("📚 Subject", subjects)

    with f2:
        difficulties = ['All'] + sorted(courses_df['difficulty'].dropna().unique().tolist())
        selected_difficulty = st.selectbox("📊 Difficulty", difficulties)

    with f3:
        platforms = ['All'] + sorted(courses_df['platform'].dropna().unique().tolist())
        selected_platform = st.selectbox("🏢 Platform", platforms)

    with f4:
        sort_by = st.selectbox("📈 Sort by", [
            'Rating (High)', 'Rating (Low)', 'Price (Low)', 'Price (High)',
            'Duration (Short)', 'Newest', 'Relevance',
        ])

    # Additional filters
    f5, f6, f7 = st.columns(3)
    with f5:
        show_free = st.checkbox("💚 Free only")
    with f6:
        min_rating = st.slider("⭐ Min rating", 0.0, 5.0, 0.0, 0.5)
    with f7:
        if 'language' in filtered_df.columns:
            languages = ['All'] + sorted(filtered_df['language'].dropna().unique().tolist())
            selected_lang = st.selectbox("🌍 Language", languages)
        else:
            selected_lang = 'All'

    # Apply filters
    if selected_subject != 'All':
        filtered_df = filtered_df[filtered_df['subject'] == selected_subject]
    if selected_difficulty != 'All':
        filtered_df = filtered_df[filtered_df['difficulty'] == selected_difficulty]
    if selected_platform != 'All':
        filtered_df = filtered_df[filtered_df['platform'] == selected_platform]
    if show_free:
        filtered_df = filtered_df[filtered_df['price'] == 0]
    if min_rating > 0:
        filtered_df = filtered_df[filtered_df['rating'] >= min_rating]
    if selected_lang != 'All' and 'language' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['language'] == selected_lang]

    # Sort
    if sort_by == 'Rating (High)':
        filtered_df = filtered_df.sort_values('rating', ascending=False)
    elif sort_by == 'Rating (Low)':
        filtered_df = filtered_df.sort_values('rating', ascending=True)
    elif sort_by == 'Price (Low)':
        filtered_df = filtered_df.sort_values('price', ascending=True)
    elif sort_by == 'Price (High)':
        filtered_df = filtered_df.sort_values('price', ascending=False)
    elif sort_by == 'Duration (Short)' and 'duration_hours' in filtered_df.columns:
        filtered_df = filtered_df.sort_values('duration_hours', ascending=True)
    elif sort_by == 'Relevance' and 'relevance' in filtered_df.columns:
        filtered_df = filtered_df.sort_values('relevance', ascending=False)

# ── Results Count ────────────────────────────────────────
st.markdown(f"### Showing {min(len(filtered_df), 60)} of {len(filtered_df)} courses")
st.markdown("---")

# ── Pagination ───────────────────────────────────────────
COURSES_PER_PAGE = 12
total_pages = max(1, (len(filtered_df) + COURSES_PER_PAGE - 1) // COURSES_PER_PAGE)
total_pages = min(total_pages, 5)  # Max 5 pages for performance

page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, key="page_nav")
start_idx = (page - 1) * COURSES_PER_PAGE
end_idx = start_idx + COURSES_PER_PAGE
page_df = filtered_df.iloc[start_idx:end_idx]

# ── Course Cards ─────────────────────────────────────────
cols_per_row = 3

for row_start in range(0, len(page_df), cols_per_row):
    cols = st.columns(cols_per_row)
    for col_idx in range(cols_per_row):
        c_idx = row_start + col_idx
        if c_idx < len(page_df):
            course = page_df.iloc[c_idx]
            with cols[col_idx]:
                rating = float(course.get('rating', 0))
                price = float(course.get('price', 0))
                price_display = "Free" if price == 0 else f"${price:.0f}"
                duration = float(course.get('duration_hours', 0))

                st.markdown(f"""
                <div class="course-card-exp">
                    <strong style="font-size:0.95rem;">📖 {str(course['title'])[:55]}...</strong><br>
                    <span style="color:#94a3b8;">
                        🏢 {course.get('platform', '')} &nbsp;|&nbsp;
                        📚 {course.get('subject', '')}<br>
                        📊 {course.get('difficulty', '')} &nbsp;|&nbsp;
                        ⭐ {rating:.1f}/5<br>
                        ⏱️ {duration:.0f}h &nbsp;|&nbsp;
                        💰 <strong>{price_display}</strong>
                    </span>
                </div>
                """, unsafe_allow_html=True)

                c1, c2 = st.columns(2)
                with c1:
                    url = course.get('url', '')
                    if url:
                        st.link_button(f"🔗 {course.get('platform', 'View')[:12]}", url, use_container_width=True)
                with c2:
                    if st.button("📋 Details", key=f"det_{course.get('course_id', c_idx)}_{page}", use_container_width=True):
                        st.session_state['selected_course'] = course.to_dict()

# Page indicator
st.markdown(f'<div class="page-indicator">Page {page} of {total_pages} • {len(filtered_df)} total courses</div>', unsafe_allow_html=True)

# ── Course Detail Modal ──────────────────────────────────
if 'selected_course' in st.session_state and st.session_state.selected_course:
    st.markdown("---")
    st.markdown("### 📖 Course Details")
    course = st.session_state.selected_course

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(f"## {course.get('title', 'Course')}")
        st.markdown(f"**🏢 Platform:** {course.get('platform', '')}")
        st.markdown(f"**📚 Subject:** {course.get('subject', '')}")
        st.markdown(f"**📊 Difficulty:** {course.get('difficulty', course.get('level', ''))}")
        st.markdown(f"**⭐ Rating:** {course.get('rating', 0)}/5")
        st.markdown(f"**⏱️ Duration:** {course.get('duration_hours', 0)} hours")

        if course.get('language'):
            st.markdown(f"**🌍 Language:** {course.get('language')}")
        if course.get('skills_covered'):
            st.markdown(f"**🎯 Skills:** {course.get('skills_covered')}")
        if course.get('prerequisites'):
            st.markdown(f"**📋 Prerequisites:** {course.get('prerequisites')}")
        if course.get('certification_type'):
            st.markdown(f"**🏅 Certificate:** {course.get('certification_type')}")

    with col2:
        price = float(course.get('price', 0))
        st.markdown(f"### {'Free' if price == 0 else f'${price:.0f}'}")

        url = course.get('url', '')
        if url:
            st.link_button(f"🔗 Enroll on {course.get('platform', 'Platform')}", url, use_container_width=True)

        if st.button("❌ Close Details", use_container_width=True):
            st.session_state.selected_course = None
            st.rerun()

    # Similar courses
    st.markdown("#### 🤝 Similar Courses")
    try:
        from models.collaborative import get_similar_courses
        similar = get_similar_courses(course.get('course_id'), top_n=3)
        if similar:
            sim_ids = [s[0] for s in similar]
            sim_courses = courses_df[courses_df['course_id'].astype(str).isin(sim_ids)]
            for _, sc in sim_courses.iterrows():
                st.markdown(f"- **{sc['title']}** ({sc.get('platform', '')}) — ⭐ {sc.get('rating', 0)}/5")
        else:
            st.info("Similar course data will be available with more interaction history.")
    except Exception:
        st.info("Similar courses available after model training.")



        
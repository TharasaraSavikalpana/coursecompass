import streamlit as st
from utils.profile_manager import get_all_profiles, load_profile, delete_profile, profile_exists
from utils.navigation import hide_default_sidebar, render_sidebar
import pandas as pd

st.set_page_config(page_title="Saved Profiles - CourseCompass", page_icon="💾", layout="wide")

hide_default_sidebar()
render_sidebar()

st.session_state.current_page = "Saved Profiles"

st.markdown('<div class="profile-header">💾 Saved Learning Profiles</div>', unsafe_allow_html=True)

st.markdown("View, load, and manage all your saved learning profiles.")

st.markdown("---")

# Load all profiles
profiles_df = get_all_profiles()

if profiles_df.empty:
    st.info("No saved profiles yet. Go to Profile Setup to create your first profile!")
    if st.button("Create Profile"):
        st.switch_page("pages/Profile.py")
else:
    st.subheader(f"📊 You have {len(profiles_df)} saved profile(s)")
    
    # Display profiles in a table
    col1, col2, col3, col4, col5, col6, col7 = st.columns([2, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
    
    with col1:
        st.write("**Learner ID**")
    with col2:
        st.write("**Subject**")
    with col3:
        st.write("**Level**")
    with col4:
        st.write("**Goal**")
    with col5:
        st.write("**Hours/Week**")
    with col6:
        st.write("**Updated**")
    with col7:
        st.write("**Actions**")
    
    st.divider()
    
    for idx, row in profiles_df.iterrows():
        col1, col2, col3, col4, col5, col6, col7 = st.columns([2, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
        
        with col1:
            st.code(row['learner_id'], language=None)
        
        with col2:
            st.write(row['subject'])
        
        with col3:
            st.write(row['level'])
        
        with col4:
            st.write(row['goal'])
        
        with col5:
            st.write(f"{int(row['weekly_hours'])}h")
        
        with col6:
            # Extract just the date from ISO timestamp
            updated_date = row['updated_at'].split('T')[0] if isinstance(row['updated_at'], str) else str(row['updated_at'])
            st.write(updated_date)
        
        with col7:
            col_load, col_del = st.columns(2)
            
            with col_load:
                if st.button("Load", key=f"load_{idx}", use_container_width=True):
                    profile = load_profile(row['learner_id'])
                    st.session_state["profile"] = profile
                    st.success(f"✅ Profile {row['learner_id']} loaded!")
                    st.switch_page("pages/Recommendations.py")
            
            with col_del:
                if st.button("Delete", key=f"del_{idx}", use_container_width=True):
                    delete_profile(row['learner_id'])
                    st.success(f"🗑️ Profile {row['learner_id']} deleted!")
                    st.rerun()
    
    st.markdown("---")
    
    st.subheader("📈 Profile Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        most_common_level = profiles_df['level'].mode()[0] if not profiles_df.empty else 'N/A'
        st.metric("Most Common Level", most_common_level)
    
    with col2:
        most_common_subject = profiles_df['subject'].mode()[0] if not profiles_df.empty else 'N/A'
        st.metric("Most Popular Subject", most_common_subject)
    
    with col3:
        avg_hours = profiles_df['weekly_hours'].mean()
        st.metric("Avg. Weekly Hours", f"{avg_hours:.1f}h")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    if st.button("➕ Create New Profile", use_container_width=True):
        st.switch_page("pages/Profile.py")

with col2:
    if st.button("🎯 Get Recommendations", use_container_width=True, type="primary"):
        st.switch_page("pages/Recommendations.py")

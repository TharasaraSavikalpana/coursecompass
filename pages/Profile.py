import streamlit as st
from utils.data_loader import get_all_data
from utils.profile_manager import save_profile, load_profile, profile_exists
from PIL import Image
from utils.navigation import hide_default_sidebar, render_sidebar
import uuid

st.set_page_config(page_title="Profile - CourseCompass", page_icon="👤", layout="wide")

hide_default_sidebar()

render_sidebar()

# Set current page
st.session_state.current_page = "Profile"

# Custom CSS
st.markdown("""
    <style>
    .profile-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #3b82f6, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] {
        background: rgba(31, 41, 55, 0.7);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(59, 130, 246, 0.2);
        backdrop-filter: blur(10px);
    }
    </style>
""", unsafe_allow_html=True)

def profile_page():
    st.markdown('<div class="profile-header">👤 Learner Profile Setup</div>', unsafe_allow_html=True)
    
    if st.session_state.get('user_role') == 'Guest':
        st.warning("👋 **Guest Mode**: Your profile preferences will be saved temporarily for this session to provide recommendations. Please log in to save permanently.")
    
    st.markdown("""
    Set up your learning profile to get personalized course recommendations. 
    The system will match courses from our catalog of 10,000+ courses based on your preferences and goals.
    """)
    
    st.markdown("---")
    
    # Load data
    courses_df, learners_df, interactions_df = get_all_data()
    
    # Get unique values from data
    available_subjects = sorted(courses_df['subject'].unique().tolist()) if not courses_df.empty else ['Machine Learning', 'Data Science', 'Web Development']
    
    # Get default/current profile values
    current_profile = st.session_state.get("profile", {})
    default_subject = current_profile.get("subject", available_subjects[0])
    if default_subject not in available_subjects:
        default_subject = available_subjects[0]
        
    default_level = current_profile.get("level", "Beginner")
    default_goal = current_profile.get("goal", "Career change")
    default_hours = current_profile.get("weekly_hours", 5)
    default_prog = current_profile.get("skill_progression", "Stay at my level")
    
    # Profile form
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Learning Preferences")
        
        preferred_subject = st.selectbox(
            "Preferred Subject Area",
            options=available_subjects,
            index=available_subjects.index(default_subject) if default_subject in available_subjects else 0,
            help="Select your primary area of interest"
        )
        
        preferred_level = st.selectbox(
            "Current Skill Level",
            options=['Beginner', 'Intermediate', 'Advanced'],
            index=['Beginner', 'Intermediate', 'Advanced'].index(default_level) if default_level in ['Beginner', 'Intermediate', 'Advanced'] else 0,
            help="Select your current expertise level in this subject"
        )
        
        weekly_hours = st.slider(
            "Weekly Study Time Available (hours)",
            min_value=1,
            max_value=20,
            value=int(default_hours),
            help="How much time can you dedicate per week? This filters courses based on duration."
        )
        
        st.info("💡 **Time Impact**: Courses longer than your available time will receive a lower score.")
    
    with col2:
        st.subheader("Learning Goals")
        
        goals_list = ['Career change', 'Skill upgrade', 'Personal interest', 'Exam preparation', 'University support', 'Skill Improvement', 'Academic']
        if default_goal not in goals_list:
            goals_list.append(default_goal)
            
        primary_goal = st.selectbox(
            "Primary Learning Goal",
            options=goals_list,
            index=goals_list.index(default_goal) if default_goal in goals_list else 0,
            help="What's your main motivation for learning? This affects course recommendations."
        )
        
        progs_list = ['Stay at my level', 'Stretch slightly', 'Push hard']
        skill_progression = st.select_slider(
            "Are you looking to challenge yourself?",
            options=progs_list,
            value=default_prog if default_prog in progs_list else 'Stay at my level',
            help="This influences whether we recommend courses above your current level"
        )
        
        st.markdown("---")
        st.markdown("**📌 Skill Matching:**")
        st.caption(
            "Our system will warn you if a course is too far from your current level. "
            "Beginner courses for Advanced learners → lower score. "
            "Advanced courses for Beginners → warning shown."
        )
        
        # Demo learner selection (optional)
        if not learners_df.empty:
            learner_ids = [None] + sorted(learners_df['learner_id'].unique().tolist()[:20])
            learner_id = st.selectbox(
                "Demo: Select Existing Learner ID (Optional)",
                options=learner_ids,
                format_func=lambda x: "New User (Temporary Session)" if x is None else f"Learner {x}",
                help="For demo: select an existing learner to see collaborative filtering in action"
            )
        else:
            learner_id = None
    
    st.markdown("---")
    
    # Action buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("💾 Save Profile", use_container_width=True):
            # Generate learner_id if not selecting existing one
            final_learner_id = learner_id if learner_id else f"user_{uuid.uuid4().hex[:8]}"
            
            profile_data = {
                "subject": preferred_subject,
                "level": preferred_level,
                "weekly_hours": weekly_hours,
                "goal": primary_goal,
                "skill_progression": skill_progression,
                "learner_id": final_learner_id,
                "preferred_subject": preferred_subject,
                "preferred_level": preferred_level,
                "primary_goal": primary_goal,
                "skill_progression": skill_progression,
            }
            
            # Save to session state
            st.session_state["profile"] = profile_data
            
            # Save to persistent storage (CSV) if not guest
            if st.session_state.get('user_role') != 'Guest':
                save_profile(final_learner_id, profile_data)
                st.success(f"✅ Profile saved successfully! (ID: {final_learner_id})")
            else:
                st.success("✅ Temporary Guest Profile saved for this session!")
    
    with col2:
        if st.button("🎯 Generate Recommendations", use_container_width=True, type="primary"):
            # Generate learner_id if not selecting existing one
            final_learner_id = learner_id if learner_id else f"user_{uuid.uuid4().hex[:8]}"
            
            profile_data = {
                "subject": preferred_subject,
                "level": preferred_level,
                "weekly_hours": weekly_hours,
                "goal": primary_goal,
                "skill_progression": skill_progression,
                "learner_id": final_learner_id,
                "preferred_subject": preferred_subject,
                "preferred_level": preferred_level,
                "primary_goal": primary_goal,
                "skill_progression": skill_progression,
            }
            
            # Save to session state
            st.session_state["profile"] = profile_data
            
            # Save to persistent storage (CSV) if not guest
            if st.session_state.get('user_role') != 'Guest':
                save_profile(final_learner_id, profile_data)
            
            st.switch_page("pages/Recommendations.py")
    
    with col3:
        if st.button("🔄 Reset to Defaults", use_container_width=True):
            st.session_state["profile"] = {
                "subject": available_subjects[0],
                "level": 'Beginner',
                "weekly_hours": 5,
                "goal": 'Career change',
                "skill_progression": 'Stay at my level',
                "learner_id": None,
                "preferred_subject": available_subjects[0],
                "preferred_level": 'Beginner',
                "primary_goal": 'Career change',
                "skill_progression": 'Stay at my level',
            }
            st.rerun()
    
    # Display current profile
    if st.session_state.get('profile'):
        st.markdown("---")
        st.subheader("📋 Current Profile Summary")
        profile = st.session_state.profile
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
               st.metric("Subject", profile.get('subject', 'Not set'))
        with col2:
               st.metric("Skill Level", profile.get('level', 'Not set'))
        with col3:
               st.metric("Weekly Hours", f"{profile.get('weekly_hours', 0)}h")
        with col4:
               st.metric("Goal", profile.get('goal', 'Not set'))

profile_page()
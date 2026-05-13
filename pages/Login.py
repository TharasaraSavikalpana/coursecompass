import streamlit as st
from utils.navigation import hide_default_sidebar, render_sidebar
from utils.auth import login_user, register_user, initialize_auth_state
import time

# Page configuration
st.set_page_config(
    page_title="CourseCompass - Login",
    page_icon="🔒",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Initialize navigation and state
hide_default_sidebar()
initialize_auth_state()
render_sidebar()

def render_login_page():
    
    # If already logged in, redirect
    if st.session_state.get('authenticated', False):
        st.success(f"You are already logged in as {st.session_state.current_user['Name']}. Redirecting...")
        time.sleep(1)
        st.switch_page("pages/User_Dashboard.py" if st.session_state.user_role == 'User' else "pages/Admin_Dashboard.py")
    
    st.markdown("<h1 style='text-align: center; color: #3b82f6;'>CourseCompass Portal</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #9ca3af; margin-bottom: 2rem;'>Sign in or create an account to access personalized learning.</p>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Login", "Register"])
    
    with tab1:
        with st.form("login_form"):
            email = st.text_input("Email Address")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
            
            if submitted:
                if not email or not password:
                    st.error("Please provide both email and password.")
                elif login_user(email, password):
                    st.success("Login successful! Redirecting...")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please try again.")

    with tab2:
        with st.form("register_form"):
            new_name = st.text_input("Full Name")
            new_email = st.text_input("Email Address")
            new_password = st.text_input("Password", type="password")
            skill_level = st.selectbox("Current Skill Level", ["Beginner", "Intermediate", "Advanced"])
            
            registered = st.form_submit_button("Create Account", use_container_width=True, type="primary")
            
            if registered:
                if not new_name or not new_email or len(new_password) < 6:
                    st.error("Please fill all fields. Password must be at least 6 characters.")
                elif register_user(new_name, new_email, new_password, skill_level):
                    st.success("Registration successful! You can now log in.")
                else:
                    st.error("Email is already registered or an error occurred.")

    st.markdown("---")
    st.markdown("### Or skip sign in")
    if st.button("Continue as Guest", use_container_width=True):
        st.session_state.user_role = 'Guest'
        st.session_state.authenticated = False
        st.session_state.current_user = None
        st.session_state.current_page = "Home"
        # Clear any previous chat state for clean guest session
        st.session_state.ai_chat_messages = []
        st.session_state.ai_current_session_id = None
        st.session_state.pop("ai_prefill_prompt", None)
        st.session_state.pop("ai_profile_ready", None)
        st.session_state.pop("ai_profile_data", None)
        st.switch_page("main.py")
        
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; font-size: 0.8rem; color: #6b7280;'>
    Admin Access: use <code>admin@coursecompass.edu</code> / <code>admin123</code><br>
    Sample Learner: use <code>learner1@student.edu</code> / <code>student123</code>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    render_login_page()

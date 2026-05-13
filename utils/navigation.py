import streamlit as st
from PIL import Image


def hide_default_sidebar():
    """Hide Streamlit's default page selector - call this FIRST in your page."""
    st.markdown(
        """
    <style>
    /* Hide Streamlit's default page selector */
    [data-testid="stSidebarNav"] { display: none !important; }
    
    /* Custom sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b0f1a 0%, #1a1f2e 100%) !important;
    }
    
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #0b0f1a 0%, #1a1f2e 100%) !important;
        display: flex !important;
        flex-direction: column !important;
        height: 100vh !important;
    }
    
    /* Sidebar content wrapper */
    section[data-testid="stSidebar"] .stVerticalBlock {
        flex: 1 !important;
        overflow-y: auto !important;
    }
    
    /* Sidebar button styling - Blue buttons */
    section[data-testid="stSidebar"] .stButton > button {
        width: 100% !important;
        background-color: #3b82f6 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        margin-bottom: 8px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
    }
    
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #2563eb !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4) !important;
    }
    
    /* Active button styling with border */
    section[data-testid="stSidebar"] .stButton > button.active-nav {
        border: 2px solid #60a5fa !important;
        box-shadow: 0 0 12px rgba(96, 165, 250, 0.6) !important;
    }
    
    /* Sidebar markdown text styling */
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #e5e7eb !important;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    """Render a custom styled sidebar navigation for all pages."""
    
    with st.sidebar:
        # Compact inline logo + app name
        try:
            logo = Image.open("assets/images/logo/logo.png")
            col1, col2 = st.columns([1, 5])
            with col1:
                st.image(logo, width=48)
            with col2:
                st.markdown(
                    '<div style="font-family: Segoe UI, Roboto, Helvetica, Arial, sans-serif; background: linear-gradient(90deg,#3b82f6,#06b6d4); -webkit-background-clip: text; color: transparent; font-weight: 800; font-size: 1.15rem; padding-top:6px;">CourseCompass</div>',
                    unsafe_allow_html=True,
                )
        except Exception:
            col1, col2 = st.columns([1, 5])
            with col1:
                st.markdown("<div style='font-size:1.4rem; padding-top:6px;'>🧭</div>", unsafe_allow_html=True)
            with col2:
                st.markdown(
                    '<div style="font-family: Segoe UI, Roboto, Helvetica, Arial, sans-serif; background: linear-gradient(90deg,#3b82f6,#06b6d4); -webkit-background-clip: text; color: transparent; font-weight: 800; font-size: 1.15rem; padding-top:6px;">CourseCompass</div>',
                    unsafe_allow_html=True,
                )
        
        # AI badge
        st.markdown("""
        <div style="text-align:center; margin-bottom:0.8rem;">
            <span style="background:linear-gradient(135deg,#6366f1,#8b5cf6);color:white;padding:3px 12px;border-radius:12px;font-size:0.7rem;font-weight:600;">🧠 AI-Powered</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Navigation items based on authenticated role
        user_role = st.session_state.get('user_role', 'Guest')
        
        nav_items = [("🏠 Home", "main.py")]
        
        if user_role == 'User':
            # Registered Learner Mode
            nav_items.extend([
                ("🧠 AI Assistant", "pages/AI_Assistant.py"),
                ("🔍 Course Explorer", "pages/Course_Explorer.py"),
                ("🎯 Recommendations", "pages/Recommendations.py"),
                ("🛤️ Learning Path", "pages/Learning_Path.py"),
                ("📊 Insights", "pages/Insights.py"),
                ("📋 My Dashboard", "pages/User_Dashboard.py"),
                ("👤 Profile", "pages/Profile.py"),
            ])
            
        elif user_role == 'Guest':
             # Guest Mode
            nav_items.extend([
                ("🧠 AI Assistant", "pages/AI_Assistant.py"),
                ("🔍 Course Explorer", "pages/Course_Explorer.py"),
                ("🎯 Recommendations", "pages/Recommendations.py"),
                ("🛤️ Learning Path", "pages/Learning_Path.py"),
                ("👤 Profile", "pages/Profile.py"),
                ("📊 Insights", "pages/Insights.py"),
                ("🔐 Login / Register", "pages/Login.py"),
            ])
            
        nav_items.append(("ℹ️ About", "pages/About.py"))
        
        # Render the buttons
        for label, page in nav_items:
            # Special styling for login/logout
            if "Login" in label:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button(label, use_container_width=True, key=f"nav_{label}", type="primary"):
                    st.session_state.current_page = label
                    st.switch_page(page)
            else:
                if st.button(label, use_container_width=True, key=f"nav_{label}"):
                    st.session_state.current_page = label
                    st.switch_page(page)
                    
        # Render Logout for authenticated users
        if user_role != 'Guest':
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🚪 Logout", use_container_width=True, type="secondary"):
                from utils.auth import logout_user
                logout_user()
                st.rerun()

        # Model learning indicator
        st.markdown("---")
        try:
            from models.online_learner import get_online_learner
            learner = get_online_learner()
            stats = learner.get_learning_stats()
            total = stats.get("total_interactions", 0)
            st.markdown(f"""
            <div style="text-align:center; padding:0.6rem; background:rgba(34,197,94,0.1); border-radius:10px; border:1px solid rgba(34,197,94,0.2);">
                <div style="font-size:0.7rem; color:#22c55e; font-weight:600;">🔄 MODEL LEARNING</div>
                <div style="font-size:0.8rem; color:#94a3b8;">{total} interactions learned</div>
            </div>
            """, unsafe_allow_html=True)
        except Exception:
            st.markdown("""
            <div style="text-align:center; padding:0.6rem; background:rgba(59,130,246,0.1); border-radius:10px; border:1px solid rgba(59,130,246,0.2);">
                <div style="font-size:0.7rem; color:#3b82f6; font-weight:600;">🧠 8-Layer ML Pipeline</div>
                <div style="font-size:0.8rem; color:#94a3b8;">Self-learning active</div>
            </div>
            """, unsafe_allow_html=True)

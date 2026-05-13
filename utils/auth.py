import streamlit as st
import sqlite3
import hashlib
from typing import Optional, Dict, Any

DB_PATH = 'database/coursecompass.db'

def get_db_connection():
    """Create a database connection with row factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def initialize_auth_state():
    """Initialize session state variables for authentication (User or Guest)."""
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None
    if 'user_role' not in st.session_state:
        st.session_state.user_role = 'Guest'

def login_user(email: str, password: str) -> bool:
    """Authenticate a user and set session state."""
    hashed_pw = hash_password(password)
    
    conn = get_db_connection()
    user = conn.execute(
        "SELECT UserID, Name, Email, Role, SkillLevel FROM Users WHERE Email = ? AND PasswordHash = ?",
        (email, hashed_pw)
    ).fetchone()
    conn.close()
    
    if user:
        st.session_state.authenticated = True
        st.session_state.current_user = dict(user)
        st.session_state.user_role = user['Role']
        # CRITICAL: Clear ALL chat state to prevent guest→user session leakage
        st.session_state.ai_chat_messages = []
        st.session_state.ai_current_session_id = None
        st.session_state.pop("ai_prefill_prompt", None)
        st.session_state.pop("ai_profile_ready", None)
        st.session_state.pop("ai_profile_data", None)
        return True
    return False

def logout_user():
    """Clear session state on logout — including all AI chat state."""
    st.session_state.authenticated = False
    st.session_state.current_user = None
    st.session_state.user_role = 'Guest'
    st.session_state.current_page = "Home"
    # CRITICAL: Clear ALL chat state to prevent user→guest session leakage
    st.session_state.ai_chat_messages = []
    st.session_state.ai_current_session_id = None
    st.session_state.pop("ai_prefill_prompt", None)
    st.session_state.pop("ai_profile_ready", None)
    st.session_state.pop("ai_profile_data", None)

def register_user(name: str, email: str, password: str, skill_level: str = 'Beginner') -> bool:
    """Register a new standard user."""
    hashed_pw = hash_password(password)
    
    conn = get_db_connection()
    try:
        conn.execute(
            """INSERT INTO Users (Name, Email, PasswordHash, Role, SkillLevel)
               VALUES (?, ?, ?, 'User', ?)""",
            (name, email, hashed_pw, skill_level)
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        # Email already exists
        return False
    except Exception as e:
        print(f"Registration error: {e}")
        return False
    finally:
        conn.close()
    
    return False

def require_auth(roles: Optional[list] = None):
    """Decorator or standard check to enforce access control."""
    if not st.session_state.get('authenticated', False):
        st.warning("Please log in to access this page.")
        st.stop()
        
    if roles and st.session_state.get('user_role') not in roles:
        st.error(f"Access Denied. This page requires {roles} privileges.")
        st.stop()

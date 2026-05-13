"""
CourseCompass — AI Assistant Page v3.0
Premium ChatGPT/Gemini-style conversational interface with:
- Conversation MEMORY (understands follow-ups)
- Memory limit indicator (40 msgs registered / 20 guests)
- Persistent history for registered users
- Clean session isolation (guest ↔ authenticated)
- Premium, modern UI with smooth interactions
"""

import streamlit as st
from datetime import datetime
from utils.navigation import hide_default_sidebar, render_sidebar
from utils.auth import initialize_auth_state

st.set_page_config(page_title="AI Assistant — CourseCompass", page_icon="🧠", layout="wide")
initialize_auth_state()
hide_default_sidebar()
render_sidebar()
st.session_state.current_page = "AI Assistant"

# ── Premium CSS ──────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* Kill default top padding */
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}
header[data-testid="stHeader"] {
    display: none !important;
}

/* Page header */
.chat-page-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0 1rem 0;
}
.chat-page-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.chat-page-subtitle {
    color: #64748b;
    font-size: 0.85rem;
    font-weight: 400;
}

/* Quick action chips */
.quick-actions {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 1rem;
}

/* Chat history sidebar */
.history-item {
    background: rgba(30,41,59,0.6);
    border: 1px solid rgba(59,130,246,0.12);
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.4rem;
    cursor: pointer;
    transition: all 0.2s ease;
    font-size: 0.82rem;
    color: #cbd5e1;
}
.history-item:hover {
    border-color: rgba(59,130,246,0.4);
    background: rgba(30,41,59,0.9);
}
.history-active {
    border-color: rgba(99,102,241,0.6) !important;
    background: rgba(99,102,241,0.1) !important;
}
.history-date {
    font-size: 0.65rem;
    color: #64748b;
    margin-top: 2px;
}

/* Message bubbles — ChatGPT-style */
.msg-user {
    background: linear-gradient(135deg, #3b82f6, #2563eb);
    color: #ffffff;
    padding: 0.8rem 1.1rem;
    border-radius: 16px 16px 4px 16px;
    margin: 0.4rem 0;
    max-width: 85%;
    margin-left: auto;
    font-size: 0.92rem;
    line-height: 1.5;
    word-wrap: break-word;
}
.msg-ai {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(59,130,246,0.15);
    color: #e2e8f0;
    padding: 0.8rem 1.1rem;
    border-radius: 16px 16px 16px 4px;
    margin: 0.4rem 0;
    max-width: 85%;
    font-size: 0.92rem;
    line-height: 1.6;
    word-wrap: break-word;
}
.msg-ai strong { color: #93c5fd; }
.msg-ai a { color: #60a5fa; text-decoration: none; }
.msg-ai a:hover { text-decoration: underline; }

/* Reasoning panel */
.reasoning-step {
    background: rgba(30,41,59,0.6);
    border-left: 3px solid #6366f1;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    border-radius: 0 8px 8px 0;
    font-size: 0.8rem;
}

/* Recommendation action card */
.rec-action-card {
    background: linear-gradient(135deg, rgba(34,197,94,0.1), rgba(59,130,246,0.1));
    border: 1px solid rgba(34,197,94,0.3);
    border-radius: 12px;
    padding: 1rem;
    margin-top: 0.8rem;
    text-align: center;
}

/* Welcome card — Premium */
.welcome-card {
    background: linear-gradient(135deg, rgba(30,41,59,0.9) 0%, rgba(15,23,42,0.9) 100%);
    border: 1px solid rgba(59,130,246,0.2);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.welcome-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}
.welcome-subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}
.capability-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.8rem;
    margin-top: 1rem;
}
.capability-item {
    background: rgba(59,130,246,0.05);
    border: 1px solid rgba(59,130,246,0.12);
    border-radius: 12px;
    padding: 0.8rem;
    text-align: left;
    transition: all 0.2s ease;
}
.capability-item:hover {
    border-color: rgba(59,130,246,0.3);
    background: rgba(59,130,246,0.08);
}
.cap-icon { font-size: 1.3rem; margin-bottom: 0.3rem; }
.cap-title { font-weight: 600; color: #e2e8f0; font-size: 0.85rem; }
.cap-desc { color: #64748b; font-size: 0.75rem; margin-top: 0.2rem; }

/* Status indicator */
.ai-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.72rem;
    color: #64748b;
    padding: 3px 10px;
    border-radius: 12px;
    background: rgba(30,41,59,0.5);
    border: 1px solid rgba(59,130,246,0.1);
}
.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #22c55e;
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* Memory indicator */
.memory-indicator {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 0.7rem;
    border-radius: 8px;
    font-size: 0.72rem;
    margin-top: 0.5rem;
}
.memory-bar-bg {
    flex: 1;
    height: 4px;
    background: rgba(255,255,255,0.05);
    border-radius: 2px;
    overflow: hidden;
}
.memory-bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.3s ease;
}

/* Thinking animation */
@keyframes thinking-bounce {
    0%, 80%, 100% { transform: scale(0); opacity: 0.5; }
    40% { transform: scale(1); opacity: 1; }
}
.thinking-dots {
    display: inline-flex;
    gap: 4px;
    padding: 8px 0;
}
.thinking-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #6366f1;
    animation: thinking-bounce 1.4s infinite ease-in-out both;
}
.thinking-dot:nth-child(1) { animation-delay: -0.32s; }
.thinking-dot:nth-child(2) { animation-delay: -0.16s; }
.thinking-dot:nth-child(3) { animation-delay: 0s; }

/* New Chat badge */
.new-chat-badge {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    padding: 2px 8px;
    border-radius: 8px;
    font-size: 0.65rem;
    font-weight: 600;
    margin-left: 4px;
}
</style>
""", unsafe_allow_html=True)


# ── Initialize state ─────────────────────────────────────
if "ai_chat_messages" not in st.session_state:
    st.session_state.ai_chat_messages = []
if "ai_current_session_id" not in st.session_state:
    st.session_state.ai_current_session_id = None
if "ai_prefill_prompt" not in st.session_state:
    st.session_state.ai_prefill_prompt = None


def _get_user_id():
    """Get current user ID or None for guests."""
    user = st.session_state.get("current_user")
    if user and isinstance(user, dict):
        return user.get("UserID")
    return None


def _is_registered():
    """Check if the current user is registered (not a guest)."""
    return st.session_state.get("user_role") == "User" and _get_user_id() is not None


# ── Layout: History sidebar + Chat area ──────────────────
history_col, chat_col = st.columns([1, 3.5])

# ── LEFT: Chat History (registered users only) ───────────
with history_col:
    st.markdown("""
    <div class="chat-page-header">
        <div>
            <div class="chat-page-title">💬 Chats</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("✨ New Chat", use_container_width=True, type="primary"):
        st.session_state.ai_chat_messages = []
        st.session_state.ai_current_session_id = None
        st.session_state.pop("ai_profile_ready", None)
        st.session_state.pop("ai_profile_data", None)
        st.rerun()

    if _is_registered():
        user_id = _get_user_id()
        try:
            from utils.chat_history import get_user_sessions, load_session

            sessions = get_user_sessions(user_id, limit=15)
            if sessions:
                st.markdown("<small style='color:#64748b; margin-top:0.5rem; display:block;'>Recent conversations</small>", unsafe_allow_html=True)
                for sess in sessions:
                    active_class = "history-active" if sess["session_id"] == st.session_state.get("ai_current_session_id") else ""
                    title = sess["title"][:40] + ("..." if len(sess["title"]) > 40 else "")

                    if st.button(f"💬 {title}", key=f"hist_{sess['session_id']}", use_container_width=True):
                        loaded = load_session(sess["session_id"])
                        if loaded:
                            # Only load if session belongs to this user
                            if loaded.get("user_id") == user_id:
                                st.session_state.ai_chat_messages = loaded["messages"]
                                st.session_state.ai_current_session_id = sess["session_id"]
                                st.rerun()
            else:
                st.markdown("<small style='color:#475569;'>No previous chats yet.</small>", unsafe_allow_html=True)
        except Exception:
            st.markdown("<small style='color:#475569;'>Chat history loading...</small>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="margin-top: 1rem; padding: 0.8rem; background: rgba(234,179,8,0.08); border: 1px solid rgba(234,179,8,0.2); border-radius: 10px;">
            <div style="font-size: 0.8rem; color: #eab308; font-weight: 600;">🔐 Guest Mode</div>
            <div style="font-size: 0.72rem; color: #94a3b8; margin-top: 0.3rem;">
                Register an account to get <strong>40 messages</strong> per chat (vs 20 for guests) and save your conversation history.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Memory usage indicator
    st.markdown("---")
    is_registered = _is_registered()
    max_msgs = 40 if is_registered else 20
    current_msgs = len(st.session_state.ai_chat_messages)
    memory_pct = min(100, (current_msgs / max_msgs) * 100)
    memory_color = "#22c55e" if memory_pct < 60 else ("#eab308" if memory_pct < 85 else "#ef4444")

    st.markdown(f"""
    <div class="memory-indicator" style="background: rgba(30,41,59,0.5); border: 1px solid rgba(59,130,246,0.1);">
        <span style="color: #94a3b8;">💬 Memory:</span>
        <div class="memory-bar-bg">
            <div class="memory-bar-fill" style="width:{memory_pct:.0f}%; background:{memory_color};"></div>
        </div>
        <span style="color: #94a3b8;">{current_msgs}/{max_msgs}</span>
    </div>
    """, unsafe_allow_html=True)

    # AI status indicator
    import os
    from dotenv import load_dotenv
    load_dotenv()
    has_openai = bool(os.getenv("OPENAI_API_KEY", ""))
    has_gemini = bool(os.getenv("GEMINI_API_KEY", ""))
    has_tavily = bool(os.getenv("TAVILY_API_KEY", ""))
    has_weather = bool(os.getenv("OPENWEATHERMAP_API_KEY", ""))

    if has_openai and has_gemini:
        status_text = "OpenAI + Gemini"
    elif has_openai:
        status_text = "OpenAI"
    elif has_gemini:
        status_text = "Gemini"
    else:
        status_text = "Offline mode"

    tools_text = []
    if has_tavily:
        tools_text.append("🌐 Web")
    if has_weather:
        tools_text.append("🌤️ Weather")

    st.markdown(f"""
    <div class="ai-status">
        <span class="status-dot"></span>
        AI: {status_text}
    </div>
    """, unsafe_allow_html=True)
    if tools_text:
        st.markdown(f"""
        <div class="ai-status" style="margin-top: 4px;">
            Tools: {' '.join(tools_text)}
        </div>
        """, unsafe_allow_html=True)


# ── RIGHT: Main Chat Area ────────────────────────────────
with chat_col:
    st.markdown("""
    <div class="chat-page-header">
        <div>
            <div class="chat-page-title">🧠 AI Learning Assistant</div>
            <div class="chat-page-subtitle">Ask me anything — courses, study plans, career advice, current events, or weather</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Show welcome card if no messages
    if not st.session_state.ai_chat_messages:
        st.markdown("""
        <div class="welcome-card">
            <div class="welcome-title">What can I help you with?</div>
            <div class="welcome-subtitle">I'm your AI-powered learning companion with internet access & conversation memory.</div>
            <div class="capability-grid">
                <div class="capability-item">
                    <div class="cap-icon">🔍</div>
                    <div class="cap-title">Find Courses</div>
                    <div class="cap-desc">Search 20,000+ courses across 12+ platforms</div>
                </div>
                <div class="capability-item">
                    <div class="cap-icon">🎯</div>
                    <div class="cap-title">Recommendations</div>
                    <div class="cap-desc">Get personalized picks from our ML pipeline</div>
                </div>
                <div class="capability-item">
                    <div class="cap-icon">📝</div>
                    <div class="cap-title">Study Plans</div>
                    <div class="cap-desc">Weekly learning schedules tailored to you</div>
                </div>
                <div class="capability-item">
                    <div class="cap-icon">🌐</div>
                    <div class="cap-title">Real-Time Search</div>
                    <div class="cap-desc">Current events, news, weather & more</div>
                </div>
                <div class="capability-item">
                    <div class="cap-icon">💬</div>
                    <div class="cap-title">Memory</div>
                    <div class="cap-desc">I remember our conversation — just say "yes" or "tell me more"</div>
                </div>
                <div class="capability-item">
                    <div class="cap-icon">🛤️</div>
                    <div class="cap-title">Career Paths</div>
                    <div class="cap-desc">Step-by-step roadmaps for your dream role</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick action buttons
        st.markdown("")
        qa_cols = st.columns(4)
        quick_prompts = [
            ("🔍 Find Python courses", "Find Python courses for beginners"),
            ("🌐 Current events", "Who is the current president of Sri Lanka?"),
            ("📝 ML study plan", "Create a 4-week study plan for Machine Learning"),
            ("🌤️ Check weather", "What is the current temperature in Colombo?"),
        ]
        for col, (label, prompt) in zip(qa_cols, quick_prompts):
            with col:
                if st.button(label, use_container_width=True, key=f"qa_{label[:8]}"):
                    st.session_state.ai_prefill_prompt = prompt
                    st.rerun()

    else:
        # Display chat messages
        for msg in st.session_state.ai_chat_messages:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🧭"):
                    st.markdown(msg["content"])

                    # Reasoning steps
                    if msg.get("reasoning") and len(msg["reasoning"]) > 0:
                        with st.expander("🔍 AI Reasoning Chain", expanded=False):
                            for step in msg["reasoning"]:
                                st.markdown(f"""
                                <div class="reasoning-step">
                                    <strong>🔧 Tool:</strong> {step.get('tool', 'N/A')}<br>
                                    <strong>📥 Input:</strong> {step.get('input', 'N/A')[:150]}<br>
                                    <strong>📤 Result:</strong> {step.get('output', 'N/A')[:200]}
                                </div>
                                """, unsafe_allow_html=True)

        # Show recommendation action button if profile is ready
        if st.session_state.get("ai_profile_ready"):
            profile = st.session_state.get("ai_profile_data")
            if profile:
                st.markdown("""
                <div class="rec-action-card">
                    <strong>🎯 Ready for personalized recommendations!</strong><br>
                    <small style="color:#94a3b8;">I've gathered enough about your preferences. Click below to see ML-powered course picks.</small>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🚀 View My Personalized Recommendations", type="primary", use_container_width=True):
                    st.session_state["ai_profile"] = profile
                    st.session_state["profile"] = profile
                    st.switch_page("pages/Recommendations.py")

    # ── Chat input ───────────────────────────────────────
    # Check memory limit
    is_registered = _is_registered()
    max_msgs = 40 if is_registered else 20
    current_msgs = len(st.session_state.ai_chat_messages)

    if current_msgs >= max_msgs:
        if not is_registered:
            st.warning(
                f"⚠️ You've reached the **{max_msgs} message limit** for guest users. "
                f"**Register for free** to get **40 messages** per chat session! "
                f"Click **New Chat** to start a fresh conversation."
            )
        else:
            st.warning(
                f"⚠️ You've reached the **{max_msgs} message limit** for this chat. "
                f"Click **New Chat** to start a fresh conversation."
            )

    # Handle prefilled prompt
    prefill = st.session_state.get("ai_prefill_prompt")
    if prefill:
        st.session_state.ai_prefill_prompt = None
        user_input = prefill
    else:
        if current_msgs >= max_msgs:
            user_input = st.chat_input("Message limit reached — start a New Chat", disabled=True)
        else:
            user_input = st.chat_input("Ask me anything — courses, study help, weather, current events...")

    if user_input and current_msgs < max_msgs:
        # Add user message
        st.session_state.ai_chat_messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now().isoformat(),
        })

        with st.chat_message("user"):
            st.write(user_input)

        # Generate AI response
        with st.chat_message("assistant", avatar="🧭"):
            with st.spinner("🧠 Thinking..."):
                try:
                    from utils.ai_agent import agent_chat
                    # CRITICAL: Pass history WITHOUT the just-appended current message.
                    # Otherwise the agent sees the user's message twice (in history AND as input),
                    # which breaks follow-up detection for "yes", "no", "tell me more", etc.
                    history_for_agent = st.session_state.ai_chat_messages[:-1]
                    response, reasoning_steps, is_profile_ready, profile_data = agent_chat(
                        user_input,
                        history_for_agent,
                        is_registered=is_registered,
                    )
                except Exception as e:
                    response = f"I'm having trouble processing that. Let me try a simpler approach! Error details: {str(e)[:100]}"
                    reasoning_steps = []
                    is_profile_ready = False
                    profile_data = None

                st.markdown(response)

                if reasoning_steps:
                    with st.expander("🔍 AI Reasoning Chain", expanded=False):
                        for step in reasoning_steps:
                            st.markdown(f"""
                            <div class="reasoning-step">
                                <strong>🔧 Tool:</strong> {step.get('tool', 'N/A')}<br>
                                <strong>📥 Input:</strong> {step.get('input', 'N/A')[:150]}<br>
                                <strong>📤 Result:</strong> {step.get('output', 'N/A')[:200]}
                            </div>
                            """, unsafe_allow_html=True)

        # Save assistant response
        st.session_state.ai_chat_messages.append({
            "role": "assistant",
            "content": response,
            "reasoning": reasoning_steps,
            "timestamp": datetime.now().isoformat(),
        })

        # Handle profile readiness
        if is_profile_ready and profile_data:
            st.session_state["ai_profile_ready"] = True
            st.session_state["ai_profile_data"] = profile_data

        # Save to database for registered users
        if _is_registered():
            try:
                from utils.chat_history import create_session, save_messages
                user_id = _get_user_id()

                if st.session_state.ai_current_session_id is None:
                    # Create new session
                    session_id = create_session(user_id, user_input[:60])
                    st.session_state.ai_current_session_id = session_id

                save_messages(st.session_state.ai_current_session_id, st.session_state.ai_chat_messages)
            except Exception as e:
                print(f"Chat save error: {e}")
        else:
            # Log for model training (guest) — NOT linked to any user account
            try:
                from utils.chat_history import log_guest_interaction
                log_guest_interaction(st.session_state.ai_chat_messages[-2:])
            except Exception:
                pass

        # Train the online learner with interaction
        try:
            from models.online_learner import get_online_learner
            learner = get_online_learner()
            learner_id = str(_get_user_id() or "guest")
            learner.record_interaction(learner_id, "ai_chat", "chat", {
                "query": user_input[:200],
                "response_length": len(response),
                "tools_used": len(reasoning_steps),
            })
        except Exception:
            pass

        st.rerun()

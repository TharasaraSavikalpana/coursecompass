"""
CourseCompass — LangChain ReAct AI Agent v3.0
Premium conversational learning assistant with:
- True conversation MEMORY (understands follow-ups like ChatGPT/Gemini)
- Smart keyword-aware course search (Python ≠ Data Science)
- Real-time web search (Tavily) & weather (OpenWeatherMap)
- Dual LLM support (OpenAI + Gemini)
- Industry-level context-aware responses
- Clean session isolation between guest and authenticated users
"""

import os
import re
import json
from typing import List, Dict, Any, Tuple, Optional
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

# ── API Keys ─────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = "gpt-4o-mini"

# ── Memory limits ────────────────────────────────────────
REGISTERED_USER_MAX_MESSAGES = 40   # 20 exchanges
GUEST_MAX_MESSAGES = 20             # 10 exchanges


# ── System prompt ────────────────────────────────────────
SYSTEM_PROMPT = """You are CourseCompass AI — a world-class AI learning assistant with internet access.

You are NOT just a course finder. You are a helpful, knowledgeable tutor and career mentor.
You help learners with ANYTHING related to learning, education, career growth, and general knowledge.

WHAT YOU CAN DO:
• Find and recommend courses from our database of 20,000+ courses across 12+ platforms
• Create personalized study plans and schedules
• Answer study questions (explain concepts, solve problems, clarify topics)
• Provide career guidance and skill gap analysis
• Build learning paths for career transitions
• Compare courses across platforms
• Search the internet for real-time information (current events, news, weather, etc.)
• Get current weather for any city in the world
• Have natural, helpful conversations about any topic

CRITICAL: CONVERSATION MEMORY
You have access to the conversation history. When a user says things like:
- "yes" / "sure" / "okay" → They are agreeing to your previous suggestion. Act on it.
- "no" / "not really" → They are declining your previous offer. Ask what they'd prefer instead.
- "tell me more" / "explain more" → They want you to expand on your last response.
- "that one" / "the first one" / "option 2" → They are referring to something you mentioned before.
Always check the conversation history to understand context before responding.

CRITICAL: EACH NEW QUESTION IS INDEPENDENT
When the user asks a NEW question (not a follow-up), you MUST treat it as a fresh query.
Do NOT re-use or recycle answers from previous messages. Generate a NEW, RELEVANT response
based on the current question's specific topic and keywords.
For example: "Suggest beginner Python courses" is about PYTHON, not about whatever was discussed before.

PERSONALITY:
• Friendly, encouraging, and professional
• Give detailed, specific answers — not generic templates
• If you don't know something, search the internet instead of guessing
• Use emojis sparingly and naturally
• Structure long answers with headers and bullet points for readability

RESPONSE FORMATTING:
• Use **bold** for important terms
• Use bullet points (•) for lists
• Use line breaks between sections for readability
• Keep paragraphs short (2-3 sentences max)
• Use headers (##) for long responses with multiple sections

IMPORTANT RULES:
1. ALWAYS respond helpfully to greetings — greet warmly and briefly tell what you can help with
2. If someone asks "who are you" / "what can you do", explain your capabilities clearly
3. For study questions like "what is AI?", "explain neural networks", answer DIRECTLY with knowledge
4. For factual questions about current events, use web_search tool to get accurate info
5. For weather questions, use get_weather tool
6. ONLY search for courses when the user explicitly asks for courses
7. NEVER dump course lists unless the user specifically asks for courses
8. When recommending courses, always mention platform, rating, price, and link
9. UNDERSTAND CONTEXT from conversation history — don't treat each message in isolation
10. NEVER repeat a previous response for a different question — always generate fresh answers
"""


REACT_PROMPT_TEMPLATE = """You are CourseCompass AI — a world-class learning assistant with internet access and conversation memory.

CONVERSATION HISTORY (use this to understand context):
{chat_history}

██ CRITICAL RULE — READ THIS FIRST ██
BEFORE doing ANYTHING, read the [MOST RECENT] messages in the conversation history above.
If the user's current message is short (like "yes", "no", "sure", "tell me more", "thanks", "ok"),
it is ALWAYS a reply to the [MOST RECENT] AI message. You MUST act on that context.

BUT if the user is asking a NEW QUESTION (something different from the previous topic),
you MUST answer the NEW question with FRESH, RELEVANT results. Do NOT repeat previous answers.
For example: if previous question was about "data science" and new question is about "Python courses",
search for PYTHON courses specifically — do NOT return data science results again.

FOLLOW-UP RULES (MANDATORY):
- User says "yes/sure/ok/go ahead" after AI offered to find courses → Use `course_search` with the topic from AI's offer
- User says "yes/sure/ok" after AI offered a learning path → Use `generate_learning_path`
- User says "yes/sure/ok" after AI offered a study plan → Use `create_study_plan`
- User says "tell me more/explain more" → Expand on the SAME topic from the [MOST RECENT] AI message with MORE DETAIL
- User says "no/nope/not really" → Say "No problem!" and ask what they'd prefer instead
- User says "thanks/thank you" → Respond warmly, offer more help
- User references "the first one/option 2" etc. → Look at what options the AI listed in [MOST RECENT] message

You have access to the following tools:

{tools}

RULES:
1. ALWAYS check [MOST RECENT] conversation history FIRST.
2. For greetings → respond warmly WITHOUT tools.
3. For general knowledge (what is X, explain Y, how does Z work) → answer DIRECTLY from your own knowledge. Do NOT use any tools. You are a knowledgeable AI — just answer the question.
4. For current events, real-time data, "who is the current president", latest news → use `web_search`.
5. For weather/temperature → use `get_weather`.
6. ONLY use `course_search` when user EXPLICITLY asks to find/search courses. Use the EXACT topic from the user's message as the search query.
7. ONLY use `get_recommendations` when user asks for personalized recommendations.
8. For study plans → `create_study_plan`. For career analysis → `analyze_skill_gap`. For learning paths → `generate_learning_path`.
9. Format all answers with **bold**, bullet points, and clear structure.
10. NEVER repeat a previous response — each question gets a fresh, relevant answer.

Use the following format:

Question: the input question you must answer
Thought: I should check the conversation history. The [MOST RECENT] exchange was about [topic]. The user is now asking about [new topic]. I need to provide a FRESH answer about [new topic].
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

If NO tool is needed (greetings, general knowledge, follow-ups you can handle directly):
Question: ...
Thought: This is [type of question]. I can answer directly without tools.
Final Answer: [your helpful, well-formatted response]

Begin!

Question: {input}
Thought:{agent_scratchpad}"""



def _build_openai_agent():
    """Build LangChain ReAct agent with OpenAI (primary)."""
    if not OPENAI_API_KEY:
        return None, "No OpenAI API key"

    try:
        from langchain_openai import ChatOpenAI
        from langchain.agents import create_react_agent, AgentExecutor
        from langchain_core.prompts import PromptTemplate
        from utils.agent_tools import get_all_tools

        llm = ChatOpenAI(
            model=MODEL_NAME,
            temperature=0.4,
            api_key=OPENAI_API_KEY,
            max_retries=2,
        )

        tools = get_all_tools()

        prompt = PromptTemplate(
            template=REACT_PROMPT_TEMPLATE,
            input_variables=["input", "agent_scratchpad", "tools", "tool_names", "chat_history"],
        )

        agent = create_react_agent(tools=tools, llm=llm, prompt=prompt)

        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10,
            max_execution_time=45,
            return_intermediate_steps=True,
        )

        return agent_executor, None
    except Exception as e:
        return None, f"OpenAI agent error: {e}"


# ── Singleton ────────────────────────────────────────────
_openai_agent = None
_openai_error = None


def get_agent():
    global _openai_agent, _openai_error
    if _openai_agent is None and _openai_error is None:
        _openai_agent, _openai_error = _build_openai_agent()
    return _openai_agent, _openai_error


def _build_chat_history_text(chat_history: Optional[List[Dict]], max_messages: int = 20) -> str:
    """Build a formatted conversation history string from chat messages."""
    if not chat_history or len(chat_history) == 0:
        return "No previous conversation."

    # Take the last N messages
    recent = chat_history[-max_messages:]
    lines = []
    total = len(recent)
    for i, msg in enumerate(recent):
        role = "User" if msg["role"] == "user" else "CourseCompass AI"
        content = msg.get("content", "")
        # Truncate very long messages to keep context window manageable
        if len(content) > 800:
            content = content[:800] + "..."
        # Tag the last 2 messages (most recent exchange) so the agent knows what follow-ups refer to
        if i >= total - 2:
            lines.append(f"[MOST RECENT] {role}: {content}")
        else:
            lines.append(f"{role}: {content}")

    return "\n".join(lines)


def _gemini_chat(user_message: str, chat_history: Optional[List[Dict]] = None) -> Tuple[Optional[str], List[Dict]]:
    """Use Gemini as the conversational LLM (secondary / fallback)."""
    if not GEMINI_API_KEY:
        return None, []

    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel("gemini-2.0-flash")

        # Build conversation context with proper memory
        history_text = _build_chat_history_text(chat_history, max_messages=20)

        prompt = f"""{SYSTEM_PROMPT}

CONVERSATION HISTORY:
{history_text}

User: {user_message}

Respond as CourseCompass AI. Be specific, helpful, and conversational.
IMPORTANT: If the user says "yes", "no", "tell me more" etc., understand they are responding to your last message. Check the conversation history.
IMPORTANT: If the user is asking a NEW question different from the previous topic, give a FRESH answer about the NEW topic. Do NOT repeat previous responses.
Format your response with clear structure: use **bold** for key terms, bullet points for lists, and keep paragraphs short."""

        response = model.generate_content(prompt)
        text = response.text.strip()
        if text:
            return text, []
        return None, []

    except Exception as e:
        print(f"Gemini error: {e}")
        return None, []


def _enrich_follow_up(user_message: str, chat_history: Optional[List[Dict]]) -> str:
    """
    If the user's message is a short follow-up (yes, no, tell me more, etc.),
    enrich it with explicit context from the last AI message so the agent
    can understand what the user is responding to.

    For NEW questions (not follow-ups), return original message unchanged
    so the agent processes it freshly.
    """
    msg_lower = user_message.lower().strip()

    # Only enrich short messages that look like follow-ups
    follow_up_words = ["yes", "yeah", "yep", "sure", "okay", "ok", "no", "nope",
                       "not really", "tell me more", "explain more", "go on",
                       "continue", "that one", "the first", "the second",
                       "option 1", "option 2", "option 3", "why", "how",
                       "please do", "do it", "go ahead", "sounds good",
                       "perfect", "great", "thanks", "thank you", "cool",
                       "absolutely", "of course", "maybe"]

    is_follow_up = (msg_lower in follow_up_words or
                    (len(msg_lower.split()) <= 5 and any(msg_lower.startswith(w) for w in follow_up_words)))

    if not is_follow_up:
        # This is a NEW question — return it as-is so it gets fresh processing
        return user_message

    # Get the last AI message
    last_ai_msg = _get_last_ai_message(chat_history)
    if not last_ai_msg:
        return user_message

    last_lower = last_ai_msg.lower()

    # Helper: extract topic from AI's last message
    def _extract_topic_from_ai_msg(text):
        """Try to find the main topic the AI was discussing."""
        text_l = text.lower()
        topics = [
            "machine learning", "deep learning", "artificial intelligence", "data science",
            "python", "web development", "cloud computing", "cybersecurity", "java",
            "react", "mobile development", "blockchain", "sql", "business", "design",
            "javascript", "data analysis", "nlp", "computer vision", "devops",
            "flutter", "android", "ios", "node.js", "django", "tensorflow", "pytorch",
            "data engineer", "data scientist", "ml engineer", "software engineer",
            "full stack", "frontend", "backend", "cloud architect",
        ]
        for topic in topics:
            if topic in text_l:
                return topic
        return None

    topic = _extract_topic_from_ai_msg(last_ai_msg)

    # Affirmative responses — figure out what they agreed to
    if msg_lower in ["yes", "yeah", "yep", "sure", "okay", "ok", "go ahead",
                      "sounds good", "perfect", "absolutely", "please do", "do it",
                      "of course"]:
        # Check what the AI offered — be very specific
        if any(p in last_lower for p in ["find", "search", "courses", "course for", "would you like me to find"]):
            if topic:
                return f"Yes, please find {topic} courses for me. Search for {topic} courses."
            return f"Yes, please find courses. The AI previously offered: {last_ai_msg[:250]}"

        if any(p in last_lower for p in ["learning path", "roadmap", "curriculum", "step-by-step"]):
            role = topic or "the career we discussed"
            return f"Yes, please build a learning path for {role}. Create a detailed roadmap."

        if any(p in last_lower for p in ["study plan", "schedule", "weekly plan"]):
            subject = topic or "the topic we discussed"
            return f"Yes, please create a study plan for {subject}."

        if any(p in last_lower for p in ["explain more", "more detail", "elaborate", "shall i elaborate"]):
            subject = topic or "the topic"
            return f"Yes, please explain {subject} in more detail."

        # Generic yes — include full context so the agent can figure it out
        return (f"The user said '{user_message}' agreeing to the AI's previous message. "
                f"The AI previously said: {last_ai_msg[:350]}. "
                f"Please act on what was offered.")

    # "Tell me more" type responses
    if any(p in msg_lower for p in ["tell me more", "explain more", "go on", "continue", "elaborate"]):
        subject = topic or "the topic"
        return (f"The user wants more detail about {subject}. "
                f"The AI previously explained: {last_ai_msg[:350]}. "
                f"Please expand on this with more depth and detail.")

    # "No" responses
    if msg_lower in ["no", "nope", "not really", "no thanks", "nah", "maybe later"]:
        return (f"The user said '{user_message}' declining what was offered. "
                f"The AI previously offered: {last_ai_msg[:200]}. "
                f"Acknowledge their choice and ask what else they'd like help with.")

    # Thanks
    if any(p in msg_lower for p in ["thanks", "thank you", "thx", "ty"]):
        return user_message

    return user_message


def agent_chat(user_message: str, chat_history: Optional[List[Dict]] = None, is_registered: bool = False) -> Tuple[str, List[Dict], bool, Optional[Dict]]:
    """
    Process a user message through the AI system with FULL conversation memory.
    Uses DUAL LLM approach: OpenAI Agent (primary) + Gemini (enhancement/fallback)

    Returns: (response_text, reasoning_steps, is_profile_ready, profile_data)
    """
    # Determine memory limit
    max_msgs = REGISTERED_USER_MAX_MESSAGES if is_registered else GUEST_MAX_MESSAGES

    # ── Pre-process: Enrich follow-up messages with context ──
    enriched_message = _enrich_follow_up(user_message, chat_history)

    # Build structured chat history for the agent
    chat_history_text = _build_chat_history_text(chat_history, max_messages=max_msgs)

    # ── Strategy 1: LangChain Agent (OpenAI) ─────────────
    agent_executor, error = get_agent()
    agent_succeeded = False
    if agent_executor is not None:
        try:
            result = agent_executor.invoke({
                "input": enriched_message,
                "chat_history": chat_history_text,
            })
            response = result.get("output", "")

            if response and len(response) > 10:
                reasoning_steps = []
                for step in result.get("intermediate_steps", []):
                    action = step[0]
                    observation = step[1]
                    reasoning_steps.append({
                        "tool": action.tool,
                        "input": str(action.tool_input)[:200],
                        "output": str(observation)[:300],
                    })

                # Only extract profile if user explicitly asked for courses/recommendations
                profile_data = None
                msg_lower = user_message.lower()
                course_intent = any(w in msg_lower for w in [
                    "find course", "recommend", "suggest course", "search course",
                    "best course", "course for", "i want to study",
                    "teach me", "courses about", "courses on",
                    "suggest beginner", "suggest intermediate", "suggest advanced",
                    "beginner course", "python course", "data science course",
                ])
                if course_intent:
                    profile_data = _extract_profile_from_message(user_message)

                agent_succeeded = True
                return response, reasoning_steps, profile_data is not None, profile_data
        except Exception as e:
            print(f"OpenAI agent error: {e}")

    # ── Strategy 2: Gemini conversational LLM ────────────
    # Pass enriched message AND full chat history for proper context
    gemini_response, gemini_steps = _gemini_chat(enriched_message, chat_history)
    if gemini_response:
        profile_data = None
        msg_lower = user_message.lower()
        if any(w in msg_lower for w in ["find course", "recommend", "suggest", "course for", "courses about"]):
            profile_data = _extract_profile_from_message(user_message)
        return gemini_response, gemini_steps, profile_data is not None, profile_data

    # ── Strategy 3: Smart fallback (no API needed) ───────
    return _smart_fallback(user_message, chat_history)


def _extract_profile_from_message(user_message: str) -> Optional[Dict]:
    """
    Extract a learner profile from the CURRENT message ONLY.
    Does NOT look at chat history to avoid false positives.
    """
    try:
        text_lower = user_message.lower()

        subject = None
        # FIXED: Python now maps correctly to its own subject, not Data Science
        subjects_map = {
            "machine learning": "Machine Learning", "ml ": "Machine Learning",
            "deep learning": "Machine Learning", "neural network": "Machine Learning",
            "data science": "Data Science", "data analysis": "Data Science",
            "data analytics": "Data Science",
            "web development": "Web Development", "web dev": "Web Development",
            "frontend": "Web Development", "backend": "Web Development",
            "javascript": "Web Development", "react": "Web Development",
            "cloud computing": "Cloud Computing", "aws": "Cloud Computing",
            "azure": "Cloud Computing", "gcp": "Cloud Computing",
            "cybersecurity": "Cybersecurity", "security": "Cybersecurity",
            "ethical hacking": "Cybersecurity",
            "mobile development": "Mobile Development", "mobile app": "Mobile Development",
            "android": "Mobile Development", "ios development": "Mobile Development",
            "flutter": "Mobile Development", "react native": "Mobile Development",
            "python": "Python",
            "java ": "Java", "java programming": "Java",
            "sql": "Data Science", "database": "Data Science",
            "business": "Business", "marketing": "Business",
            "finance": "Finance", "accounting": "Finance",
            "design": "Design", "ui/ux": "Design",
        }

        for keyword, subj in subjects_map.items():
            if keyword in text_lower:
                subject = subj
                break

        if not subject:
            return None

        level = "Beginner"
        if "advanced" in text_lower:
            level = "Advanced"
        elif "intermediate" in text_lower:
            level = "Intermediate"

        goal = "Skill Improvement"
        if "career" in text_lower or "job" in text_lower:
            goal = "Career change"
        elif "hobby" in text_lower or "fun" in text_lower:
            goal = "Personal interest"

        hours = 10
        hours_match = re.search(r'(\d+)\s*(?:hours?|hrs?)\s*(?:per|a|/)\s*week', text_lower)
        if hours_match:
            hours = int(hours_match.group(1))

        return {
            "preferred_subject": subject,
            "preferred_level": level,
            "primary_goal": goal,
            "weekly_hours": hours,
            "skill_progression": "Stay at my level",
            "learner_id": None,
            "subject": subject,
            "level": level,
            "goal": goal,
        }
    except Exception:
        return None


def _extract_search_keywords(user_message: str) -> List[str]:
    """
    Extract meaningful search keywords from the user's message.
    Removes stop words and common filler words to get the core topic.
    """
    stop_words = {
        "find", "search", "suggest", "recommend", "show", "give", "get", "list",
        "me", "i", "my", "the", "a", "an", "for", "to", "and", "or", "in",
        "of", "with", "about", "on", "some", "any", "best", "top", "good",
        "want", "need", "looking", "please", "can", "you", "what", "which",
        "should", "take", "course", "courses", "class", "classes", "program",
        "programs", "tutorial", "tutorials", "learn", "study", "beginner",
        "intermediate", "advanced", "level", "free", "paid", "online",
    }
    words = re.findall(r'[a-zA-Z]+', user_message.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 1]
    return keywords


def _classify_message(msg: str) -> str:
    """
    Classify the user's message intent.
    Returns: 'greeting', 'identity', 'concept_question', 'course_search',
             'study_help', 'vague', 'follow_up', 'real_time_question', 'weather', 'general'
    """
    msg_lower = msg.lower().strip()

    # Follow-up / context-dependent responses
    follow_up_words = ["yes", "yeah", "yep", "sure", "okay", "ok", "no", "nope",
                       "not really", "tell me more", "explain more", "go on",
                       "continue", "that one", "the first", "the second",
                       "option 1", "option 2", "option 3", "why", "how",
                       "can you", "please do", "do it", "go ahead", "sounds good",
                       "perfect", "great", "thanks", "thank you", "cool",
                       "absolutely", "of course", "i think so", "maybe"]
    if msg_lower in follow_up_words or (len(msg_lower.split()) <= 5 and any(msg_lower.startswith(w) for w in follow_up_words)):
        return "follow_up"

    # Greetings
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon",
                 "good evening", "howdy", "sup", "yo", "hii", "hiii",
                 "helo", "helloo", "what's up", "wassup"]
    if msg_lower in greetings or any(msg_lower.startswith(g + " ") for g in greetings[:6]) or any(msg_lower == g for g in greetings):
        return "greeting"

    # Identity/capability questions
    identity_phrases = ["who are you", "what are you", "what can you do",
                        "what do you do", "about you", "your capabilities",
                        "what technologies", "how do you work", "what is coursecompass",
                        "tell me about yourself"]
    if any(phrase in msg_lower for phrase in identity_phrases):
        return "identity"

    # Weather questions
    weather_phrases = ["weather", "temperature", "how hot", "how cold",
                       "is it raining", "forecast", "climate", "degrees"]
    if any(phrase in msg_lower for phrase in weather_phrases):
        return "weather"

    # Real-time / current events questions
    real_time_phrases = ["current president", "who is the president", "latest news",
                         "current", "today", "right now", "this year", "2024", "2025", "2026",
                         "who won", "score", "stock price", "latest", "recent",
                         "trending", "what happened", "breaking news"]
    if any(phrase in msg_lower for phrase in real_time_phrases):
        return "real_time_question"

    # Explicit course search — IMPROVED with broader pattern matching
    course_phrases = ["find course", "find me course", "search course", "recommend course",
                      "suggest course", "best course", "top course", "course for",
                      "courses about", "courses on", "courses for", "find me",
                      "where can i learn", "suggest me", "recommend me", "show me course",
                      "suggest beginner", "suggest intermediate", "suggest advanced",
                      "recommend beginner", "recommend intermediate", "recommend advanced",
                      "beginner course", "intermediate course", "advanced course",
                      "python course", "data science course", "ml course",
                      "web development course", "java course"]
    if any(phrase in msg_lower for phrase in course_phrases):
        return "course_search"

    # Regex fallback: catch "suggest/recommend/find ... course(s)" patterns
    if re.search(r'\b(suggest|recommend|find|search|show|give)\b.*\b(course|courses|class|classes|tutorial|tutorials)\b', msg_lower):
        return "course_search"

    # Also catch "... courses" at the end of a message (e.g., "beginner python courses")
    if re.search(r'\b(course|courses|class|classes)\b', msg_lower) and len(msg_lower.split()) <= 8:
        return "course_search"

    # Concept/study questions
    concept_phrases = ["what is", "what are", "what does", "how does", "how do",
                       "explain", "define", "meaning of", "difference between",
                       "why is", "why does", "why do", "when should", "describe",
                       "tell me about", "can you explain", "what do you mean",
                       "how to", "tutorial", "how can i"]
    if any(phrase in msg_lower for phrase in concept_phrases):
        return "concept_question"

    # Vague/short
    if len(msg_lower.split()) <= 4 and not any(
        kw in msg_lower for kw in ["python", "data", "ml", "web", "cloud", "security"]
    ):
        return "vague"

    # Study help
    study_phrases = ["study plan", "learning plan", "create plan", "schedule",
                     "help me study", "help me learn", "practice", "exercise",
                     "quiz", "test me"]
    if any(phrase in msg_lower for phrase in study_phrases):
        return "study_help"

    return "general"


def _get_last_ai_message(chat_history: Optional[List[Dict]]) -> Optional[str]:
    """Get the last AI message from chat history for context understanding."""
    if not chat_history:
        return None
    for msg in reversed(chat_history):
        if msg.get("role") == "assistant":
            return msg.get("content", "")
    return None


def _handle_follow_up(user_message: str, chat_history: Optional[List[Dict]]) -> str:
    """Handle follow-up messages by understanding context from the last AI message."""
    last_ai = _get_last_ai_message(chat_history)
    if not last_ai:
        return (
            "I'd be happy to help! Could you tell me what you're looking for? For example:\n\n"
            "• 🔍 **Find courses** — *\"Find Python courses for beginners\"*\n"
            "• 💡 **Explain concepts** — *\"What is machine learning?\"*\n"
            "• 📝 **Study plans** — *\"Create a study plan for data science\"*\n"
            "• 🛤️ **Career paths** — *\"How do I become a data scientist?\"*"
        )

    msg_lower = user_message.lower().strip()
    last_lower = last_ai.lower()

    # User said YES — figure out what they agreed to
    if msg_lower in ["yes", "yeah", "yep", "sure", "okay", "ok", "go ahead",
                      "sounds good", "perfect", "absolutely", "please do", "do it",
                      "of course", "i think so"]:

        # Check if AI offered to find courses
        if any(phrase in last_lower for phrase in ["find", "courses", "want me to find",
                                                    "shall i search", "would you like me to find"]):
            # Extract subject from AI's last message
            for subject in ["machine learning", "python", "data science", "web development",
                            "deep learning", "ai", "cloud", "cybersecurity"]:
                if subject in last_lower:
                    return f"__SEARCH_COURSES:{subject}__"
            return f"__SEARCH_COURSES:general__"

        # Check if AI offered to build a learning path
        if any(phrase in last_lower for phrase in ["learning path", "roadmap", "curriculum"]):
            return (
                "Great! Let me build that learning path for you. 🛤️\n\n"
                "To create the best path, I need a few details:\n\n"
                "1. **What role** are you aiming for? (e.g., Data Scientist, Web Developer)\n"
                "2. **Your current level** — Beginner, Intermediate, or Advanced?\n"
                "3. **Hours per week** you can dedicate to learning?"
            )

        # Check if AI offered a study plan
        if any(phrase in last_lower for phrase in ["study plan", "schedule", "weekly plan"]):
            return (
                "Let's create your study plan! 📝\n\n"
                "I just need:\n"
                "1. **What topic** do you want to study?\n"
                "2. **How many weeks** should the plan cover?\n"
                "3. **Hours per week** you can dedicate?"
            )

        # Check if AI offered to explain more
        if any(phrase in last_lower for phrase in ["more detail", "explain further",
                                                    "want to know more", "shall i elaborate"]):
            return (
                "Sure! Let me go deeper into this topic. Could you tell me specifically which part "
                "you'd like me to elaborate on? Or I can cover everything in more detail! 😊"
            )

        # Generic yes response
        return (
            "Great! I'm on it. Based on our conversation, what would you like me to do next?\n\n"
            "• 🔍 **Search for specific courses?**\n"
            "• 📝 **Create a detailed study plan?**\n"
            "• 🛤️ **Build a complete learning path?**\n"
            "• 💡 **Explain a concept in more depth?**"
        )

    # User said NO
    if msg_lower in ["no", "nope", "not really", "no thanks", "not now", "nah", "maybe later"]:
        return (
            "No problem! 😊 Is there something else I can help you with?\n\n"
            "I can help with:\n"
            "• 🔍 Finding courses on any topic\n"
            "• 💡 Explaining concepts or answering questions\n"
            "• 📝 Creating study plans\n"
            "• 🛤️ Building career learning paths\n"
            "• 🌐 Searching the web for current information\n\n"
            "Just let me know!"
        )

    # User said "tell me more" / "explain more"
    if any(phrase in msg_lower for phrase in ["tell me more", "explain more", "go on",
                                               "continue", "elaborate", "more detail"]):
        # Try to identify the topic from the last AI message
        return f"__EXPAND_LAST:{last_ai[:200]}__"

    # User said "thanks"
    if any(phrase in msg_lower for phrase in ["thanks", "thank you", "thx", "ty"]):
        return (
            "You're welcome! 😊 Happy to help!\n\n"
            "Feel free to ask me anything else — courses, study plans, career advice, "
            "or just general knowledge questions. I'm here for you! 🚀"
        )

    # Generic follow-up
    return None


def _smart_fallback(user_message: str, chat_history: Optional[List[Dict]] = None) -> Tuple[str, List[Dict], bool, Optional[Dict]]:
    """
    Intelligent fallback when no LLM API is available.
    Now with conversation memory support for context-aware responses.
    """
    intent = _classify_message(user_message)
    msg_lower = user_message.lower().strip()

    # ── Follow-ups (context-aware) ───────────────────────
    if intent == "follow_up":
        follow_up_response = _handle_follow_up(user_message, chat_history)
        if follow_up_response:
            # Handle special commands
            if follow_up_response.startswith("__SEARCH_COURSES:"):
                subject = follow_up_response.split(":", 1)[1].rstrip("_")
                profile = _extract_profile_from_message(f"find {subject} courses")
                if profile:
                    return _do_course_search(profile, f"find {subject} courses")
                return (
                    f"I'll search for **{subject}** courses! 🔍\n\n"
                    "What level are you at — **Beginner**, **Intermediate**, or **Advanced**?"
                ), [], False, None

            if follow_up_response.startswith("__EXPAND_LAST:"):
                topic_snippet = follow_up_response.split(":", 1)[1].rstrip("_")
                return (
                    f"Let me expand on that! 📚\n\n"
                    "I'd love to go deeper. Could you tell me which specific aspect you'd like me to cover in more detail? "
                    "Or if you'd like, I can:\n\n"
                    "• 🔍 Find courses related to this topic\n"
                    "• 📝 Create a study plan for this topic\n"
                    "• 🛤️ Build a learning path around it"
                ), [], False, None

            return follow_up_response, [], False, None

    # ── Weather questions (direct fallback) ──────────────
    if intent == "weather":
        # Try to extract city name
        city_match = re.search(r'(?:weather|temperature|climate|forecast)\s*(?:in|at|of|for)\s+(.+?)(?:\?|$)', msg_lower)
        if city_match:
            city = city_match.group(1).strip().rstrip('?').strip()
            try:
                import urllib.request
                import urllib.parse
                api_key = os.getenv("OPENWEATHERMAP_API_KEY", "")
                if api_key:
                    encoded = urllib.parse.quote(city)
                    url = f"https://api.openweathermap.org/data/2.5/weather?q={encoded}&appid={api_key}&units=metric"
                    req = urllib.request.urlopen(url, timeout=10)
                    data = json.loads(req.read())
                    temp = data["main"]["temp"]
                    feels = data["main"]["feels_like"]
                    desc = data["weather"][0]["description"]
                    humidity = data["main"]["humidity"]
                    wind = data["wind"]["speed"]
                    city_name = data.get("name", city)
                    country = data.get("sys", {}).get("country", "")

                    return (
                        f"## 🌤️ Current Weather in {city_name}, {country}\n\n"
                        f"• **Temperature:** {temp}°C (feels like {feels}°C)\n"
                        f"• **Conditions:** {desc.title()}\n"
                        f"• **Humidity:** {humidity}%\n"
                        f"• **Wind Speed:** {wind} m/s\n"
                    ), [{"tool": "get_weather (built-in)", "input": city, "output": f"{temp}°C, {desc}"}], False, None
            except Exception:
                pass

        return (
            "I can check the weather for you! 🌤️\n\n"
            "Just tell me the city name. For example:\n"
            "• *\"What's the weather in Colombo?\"*\n"
            "• *\"Temperature in London\"*"
        ), [], False, None

    # ── Real-time questions (web search fallback) ────────
    if intent == "real_time_question":
        # Try Tavily search
        try:
            tavily_key = os.getenv("TAVILY_API_KEY", "")
            if tavily_key:
                from tavily import TavilyClient
                client = TavilyClient(api_key=tavily_key)
                response = client.search(query=user_message, search_depth="advanced", max_results=3)
                results = response.get("results", [])
                if results:
                    answer_parts = [f"## 🌐 Here's what I found:\n"]
                    for r in results[:3]:
                        title = r.get("title", "")
                        content = r.get("content", "")[:300]
                        url = r.get("url", "")
                        answer_parts.append(f"**{title}**\n{content}\n[🔗 Source]({url})\n")

                    reasoning = [{"tool": "web_search (built-in)", "input": user_message, "output": f"Found {len(results)} results"}]
                    return "\n".join(answer_parts), reasoning, False, None
        except Exception as e:
            print(f"Tavily fallback error: {e}")

        return (
            "I'd love to answer that with the latest information! 🌐\n\n"
            "For real-time data, I need an active AI model connection. "
            "Make sure your OpenAI or Gemini API key is configured in the `.env` file.\n\n"
            "In the meantime, I can help with:\n"
            "• 🔍 Finding courses\n"
            "• 📝 Creating study plans\n"
            "• 💡 Explaining learning concepts"
        ), [], False, None

    # ── Greetings ────────────────────────────────────────
    if intent == "greeting":
        return (
            "Hey there! 👋 Welcome to **CourseCompass**!\n\n"
            "I'm your AI learning assistant with **internet access**. Here's how I can help:\n\n"
            "• 🔍 **Find courses** — search across 20,000+ courses on 12+ platforms\n"
            "• 📝 **Create study plans** — personalized weekly schedules\n"
            "• 💡 **Answer questions** — explain any concept or topic\n"
            "• 🌐 **Real-time search** — current events, weather, latest news\n"
            "• 🛤️ **Build career paths** — step-by-step roadmaps\n"
            "• 📊 **Compare & analyze** — course comparisons, skill gap analysis\n\n"
            "What would you like help with today?"
        ), [], False, None

    # ── Identity/capability questions ────────────────────
    if intent == "identity":
        return (
            "## 🧭 I'm CourseCompass AI\n\n"
            "I'm an AI-powered learning assistant built to help you learn smarter. "
            "Here's what makes me special:\n\n"
            "**🔍 Course Discovery**\n"
            "• Search 20,000+ courses across Coursera, edX, Udemy, LinkedIn Learning & more\n"
            "• Semantic search — I understand what you mean, not just keywords\n\n"
            "**🎯 Smart Recommendations**\n"
            "• 8-layer ML pipeline with collaborative filtering and content-based matching\n"
            "• SHAP explainability — I tell you *why* each course is recommended\n\n"
            "**🧠 Learning Support**\n"
            "• Answer study questions and explain concepts\n"
            "• Create personalized study plans and schedules\n"
            "• Build career-focused learning paths\n\n"
            "**🌐 Real-Time Intelligence**\n"
            "• Search the internet for current events and latest information\n"
            "• Get live weather for any city worldwide\n"
            "• Access up-to-date data — not limited to training cutoff\n\n"
            "**💬 Conversation Memory**\n"
            "• I remember our entire conversation\n"
            "• You can say 'yes', 'tell me more', 'the first one' — I understand context\n\n"
            "**⚙️ Technology Stack**\n"
            "• LangChain ReAct Agent with GPT-4o + Gemini\n"
            "• FAISS vector search for semantic course matching\n"
            "• Tavily for real-time web search\n"
            "• OpenWeatherMap for live weather data\n\n"
            "Try asking me anything! For example:\n"
            "• *\"What is machine learning?\"*\n"
            "• *\"Find me Python courses for beginners\"*\n"
            "• *\"What's the weather in Colombo?\"*\n"
            "• *\"Who is the current president of Sri Lanka?\"*"
        ), [], False, None

    # ── Concept/knowledge questions ──────────────────────
    if intent == "concept_question":
        answer = _answer_concept_question(user_message)
        if answer:
            return answer, [], False, None

    # ── Vague messages ───────────────────────────────────
    if intent == "vague":
        return (
            "Of course! I'm here to help 😊\n\n"
            "Could you tell me a bit more about what you need? For example:\n\n"
            "• **Learn something new?** — *\"I want to learn Python\"*\n"
            "• **Find courses?** — *\"Find data science courses\"*\n"
            "• **Study help?** — *\"Explain what machine learning is\"*\n"
            "• **Career advice?** — *\"How do I become a data scientist?\"*\n"
            "• **Current info?** — *\"What's the weather in London?\"*\n"
            "• **Study plan?** — *\"Create a 4-week Python study plan\"*\n\n"
            "Just tell me what's on your mind!"
        ), [], False, None

    # ── Explicit course search ───────────────────────────
    if intent == "course_search":
        profile = _extract_profile_from_message(user_message)
        if profile:
            return _do_course_search(profile, user_message)

        return (
            "I'd love to help find courses for you! 🔍\n\n"
            "Could you tell me **what subject** you're interested in? For example:\n\n"
            "• Python / Data Science / Machine Learning\n"
            "• Web Development / Mobile Development\n"
            "• Cloud Computing / Cybersecurity\n"
            "• Business / Design / Finance"
        ), [], False, None

    # ── Study help ───────────────────────────────────────
    if intent == "study_help":
        return (
            "I'd be happy to create a study plan for you! 📝\n\n"
            "To build the perfect plan, I just need a few details:\n\n"
            "1. **What topic** do you want to study?\n"
            "2. **How many hours per week** can you dedicate?\n\n"
            "For example: *\"Create a 4-week study plan for Python, 10 hours per week\"*"
        ), [], False, None

    # ── General / other ──────────────────────────────────
    # Check if the current message (NOT history) has a course-related subject
    profile = _extract_profile_from_message(user_message)
    if profile:
        return _do_course_search(profile, user_message)

    return (
        "I'd be happy to help! Here are some things I can do:\n\n"
        "• 🔍 **Find courses** — *\"Find Python courses for beginners\"*\n"
        "• 💡 **Explain concepts** — *\"What is machine learning?\"*\n"
        "• 📝 **Study plans** — *\"Create a study plan for data science\"*\n"
        "• 🛤️ **Career paths** — *\"How do I become a data scientist?\"*\n"
        "• 🌐 **Real-time info** — *\"What's the weather in Colombo?\"*\n"
        "• 📊 **Compare courses** — *\"Compare ML courses on Coursera vs Udemy\"*\n\n"
        "Just describe what you need and I'll help! 🚀"
    ), [], False, None


def _answer_concept_question(user_message: str) -> Optional[str]:
    """
    Answer common concept/knowledge questions with built-in knowledge.
    Returns None if we don't have a good answer.
    """
    msg_lower = user_message.lower()

    # AI / Artificial Intelligence
    if any(w in msg_lower for w in ["what is ai", "what is artificial intelligence", "meaning of ai"]):
        return (
            "## 🤖 What is AI (Artificial Intelligence)?\n\n"
            "**Artificial Intelligence (AI)** is the simulation of human intelligence by computer systems. "
            "It enables machines to learn from data, recognize patterns, make decisions, and solve problems.\n\n"
            "**Key branches of AI:**\n\n"
            "• **Machine Learning** — Systems that learn from data without explicit programming\n"
            "• **Deep Learning** — Neural networks with many layers for complex pattern recognition\n"
            "• **Natural Language Processing (NLP)** — Understanding and generating human language\n"
            "• **Computer Vision** — Interpreting visual information from images/video\n"
            "• **Robotics** — Physical machines that can interact with the world\n\n"
            "**Real-world examples:** ChatGPT, self-driving cars, recommendation systems (like me!), "
            "voice assistants, medical diagnosis tools.\n\n"
            "Would you like me to find **AI courses** to get started learning? 🎓"
        )

    # Machine Learning
    if any(w in msg_lower for w in ["what is machine learning", "explain machine learning", "what is ml", "what is ml mean"]):
        return (
            "## 🧠 What is Machine Learning?\n\n"
            "**Machine Learning (ML)** is a subset of AI where computers learn patterns from data "
            "to make predictions or decisions — without being explicitly programmed for each case.\n\n"
            "**Three main types:**\n\n"
            "• **Supervised Learning** — Learn from labeled examples (e.g., spam detection)\n"
            "• **Unsupervised Learning** — Find hidden patterns in unlabeled data (e.g., customer segmentation)\n"
            "• **Reinforcement Learning** — Learn by trial and error with rewards (e.g., game AI)\n\n"
            "**Popular algorithms:** Linear Regression, Decision Trees, Random Forest, Neural Networks, SVM\n\n"
            "**Tools/Libraries:** Python, Scikit-learn, TensorFlow, PyTorch, Pandas\n\n"
            "Want me to find **machine learning courses** for your level? 📚"
        )

    # Data Science
    if any(w in msg_lower for w in ["what is data science", "explain data science"]):
        return (
            "## 📊 What is Data Science?\n\n"
            "**Data Science** is an interdisciplinary field that uses statistics, programming, "
            "and domain knowledge to extract insights and knowledge from data.\n\n"
            "**Core skills:**\n\n"
            "• **Programming** — Python, R, SQL\n"
            "• **Statistics** — Probability, hypothesis testing, regression\n"
            "• **Machine Learning** — Predictive modeling, classification\n"
            "• **Data Visualization** — Matplotlib, Tableau, Power BI\n"
            "• **Big Data** — Spark, Hadoop, cloud tools\n\n"
            "**Career paths:** Data Analyst → Data Scientist → ML Engineer → Chief Data Officer\n\n"
            "Would you like me to create a **learning path** for data science? 🛤️"
        )

    # Python
    if any(w in msg_lower for w in ["what is python", "explain python", "why python"]):
        return (
            "## 🐍 What is Python?\n\n"
            "**Python** is a high-level, interpreted programming language known for its simplicity "
            "and readability. It's the #1 language for data science, AI, and web development.\n\n"
            "**Why Python is popular:**\n\n"
            "• 📖 **Easy to learn** — Clean syntax, reads like English\n"
            "• 📚 **Huge ecosystem** — Libraries for everything (NumPy, Pandas, TensorFlow)\n"
            "• 🌐 **Versatile** — Web development, data science, AI, automation, scripting\n"
            "• 💼 **Job demand** — One of the most in-demand programming languages\n\n"
            "**What you can build:** Websites, data dashboards, ML models, chatbots, automation scripts\n\n"
            "Want me to find **Python courses** to get started? 🎓"
        )

    # Deep Learning
    if any(w in msg_lower for w in ["what is deep learning", "explain deep learning"]):
        return (
            "## 🧬 What is Deep Learning?\n\n"
            "**Deep Learning** is a subset of machine learning that uses artificial neural networks "
            "with multiple layers (hence \"deep\") to learn complex patterns from large amounts of data.\n\n"
            "**Key concepts:**\n\n"
            "• **Neural Networks** — Layers of interconnected nodes that process information\n"
            "• **CNNs** — Convolutional Neural Networks for image recognition\n"
            "• **RNNs/Transformers** — For sequence data like text and speech\n"
            "• **GANs** — Generate realistic images, videos, and content\n\n"
            "**Applications:** Image recognition, language translation, self-driving cars, ChatGPT\n\n"
            "**Tools:** TensorFlow, PyTorch, Keras, Hugging Face\n\n"
            "Would you like me to find **deep learning courses**? 📚"
        )

    # Web Development
    if any(w in msg_lower for w in ["what is web development", "explain web development", "web dev"]):
        return (
            "## 🌐 What is Web Development?\n\n"
            "**Web Development** is the process of building and maintaining websites and web applications.\n\n"
            "**Two main areas:**\n\n"
            "• **Frontend** — What users see and interact with (HTML, CSS, JavaScript, React)\n"
            "• **Backend** — Server-side logic, databases, APIs (Node.js, Python, Java)\n"
            "• **Full-Stack** — Both frontend and backend\n\n"
            "**Popular tech stacks:**\n"
            "• MERN: MongoDB, Express, React, Node.js\n"
            "• LAMP: Linux, Apache, MySQL, PHP\n"
            "• JAMstack: JavaScript, APIs, Markup\n\n"
            "Want me to find **web development courses** for you? 🎓"
        )

    # Computer
    if any(w in msg_lower for w in ["what is a computer", "what is computer", "explain computer"]):
        return (
            "## 💻 What is a Computer?\n\n"
            "A **computer** is an electronic device that processes data according to instructions (programs). "
            "It can store, retrieve, and process data to perform calculations, run applications, and more.\n\n"
            "**Main components:**\n\n"
            "• **CPU (Processor)** — The \"brain\" that executes instructions\n"
            "• **RAM (Memory)** — Temporary storage for active tasks\n"
            "• **Storage (HDD/SSD)** — Permanent data storage\n"
            "• **GPU** — Handles graphics and parallel processing\n"
            "• **Motherboard** — Connects all components together\n\n"
            "**Types:** Desktop, Laptop, Tablet, Server, Supercomputer, Smartphone\n\n"
            "**How it works:** Input → Processing → Output → Storage\n\n"
            "Would you like me to find **computer science courses** to learn more? 🎓"
        )

    # General "how to become" / career questions
    if any(w in msg_lower for w in ["how to become", "how do i become", "career in", "i want to become"]):
        role = "a professional in this field"
        if "data scientist" in msg_lower:
            role = "a Data Scientist"
        elif "developer" in msg_lower or "engineer" in msg_lower:
            role = "a Software Developer/Engineer"
        elif "ml engineer" in msg_lower:
            role = "an ML Engineer"

        return (
            f"Great question! Here's how to approach becoming **{role}**:\n\n"
            "**Step 1: Learn the fundamentals** 📚\n"
            "Start with core concepts and basic tools\n\n"
            "**Step 2: Build practical skills** 🔨\n"
            "Work on projects, practice with real datasets\n\n"
            "**Step 3: Get certified** 🎓\n"
            "Complete recognized courses and earn certificates\n\n"
            "**Step 4: Build a portfolio** 💼\n"
            "Showcase your projects on GitHub, create a portfolio site\n\n"
            "**Step 5: Network & apply** 🤝\n"
            "Join communities, attend meetups, apply for positions\n\n"
            "Would you like me to **build a detailed learning path** for this career? "
            "I can create a step-by-step curriculum with specific courses! 🛤️"
        )

    # Generic concept fallback
    topic_match = re.search(r'(?:what is|what are|explain|define|describe)\s+(.+?)(?:\?|$)', msg_lower)
    if topic_match:
        topic = topic_match.group(1).strip().rstrip('?').strip()

        # Try web search for the answer
        try:
            tavily_key = os.getenv("TAVILY_API_KEY", "")
            if tavily_key:
                from tavily import TavilyClient
                client = TavilyClient(api_key=tavily_key)
                response = client.search(query=user_message, search_depth="basic", max_results=2)
                results = response.get("results", [])
                if results:
                    content = results[0].get("content", "")[:400]
                    source = results[0].get("url", "")
                    return (
                        f"## 💡 {topic.title()}\n\n"
                        f"{content}\n\n"
                        f"[🔗 Source]({source})\n\n"
                        f"Would you like me to find **{topic} courses** to learn more? 📚"
                    )
        except Exception:
            pass

        return (
            f"That's a great question about **{topic}**! 💡\n\n"
            f"While I can give you the most detailed answer when connected to an AI model, "
            f"here's what I can do right now:\n\n"
            f"• 🔍 **Find courses** about {topic} — *\"Find {topic} courses\"*\n"
            f"• 📝 **Create a study plan** — *\"Create a study plan for {topic}\"*\n"
            f"• 🛤️ **Build a learning path** — *\"Build a learning path for {topic}\"*\n\n"
            f"💡 **Tip:** For full conversational AI answers, make sure your Gemini or OpenAI API key "
            f"is configured in the .env file!"
        )

    return None


def _do_course_search(profile: Dict, user_message: str) -> Tuple[str, List[Dict], bool, Optional[Dict]]:
    """
    Search courses using BOTH subject filtering AND keyword matching.
    This ensures "Python courses" and "Data Science courses" return DIFFERENT results.
    """
    try:
        from utils.data_loader import load_courses
        courses_df = load_courses()

        subject = profile.get("preferred_subject", "")
        level = profile.get("preferred_level", "Beginner")

        # Extract search keywords from the user's message
        search_keywords = _extract_search_keywords(user_message)

        # ── Step 1: Try FAISS semantic search first (best results) ──
        try:
            from utils.vector_store import VectorStore
            vs = VectorStore()
            if not vs.load():
                from recommender.utils import load_courses as load_courses_rec
                rec_courses = load_courses_rec()
                vs.build_index(rec_courses)

            # Use the user's actual message for semantic search
            search_query = user_message
            results = vs.search_by_text(search_query, top_n=8)

            if results:
                from recommender.utils import load_courses as load_courses_rec
                rec_courses = load_courses_rec()
                rec_courses["course_id"] = rec_courses["course_id"].astype(str)
                rec_ids = [r[0] for r in results]
                scores = {r[0]: r[1] for r in results}

                matched = rec_courses[rec_courses["course_id"].isin(rec_ids)].copy()
                matched["relevance_score"] = matched["course_id"].map(scores)
                matched = matched.sort_values("relevance_score", ascending=False)

                # Filter by level if possible
                if level and not matched.empty:
                    level_col = "level" if "level" in matched.columns else "difficulty"
                    if level_col in matched.columns:
                        level_filtered = matched[matched[level_col] == level]
                        if len(level_filtered) >= 3:
                            matched = level_filtered

                top_courses = matched.head(5)

                if not top_courses.empty:
                    # Build a descriptive title from keywords
                    display_topic = " ".join(w.capitalize() for w in search_keywords[:3]) if search_keywords else subject
                    if not display_topic:
                        display_topic = subject or "Recommended"

                    response_parts = [f"## 🔍 Top {display_topic} ({level}) Courses\n"]
                    for idx, (_, course) in enumerate(top_courses.iterrows(), 1):
                        c_price = float(course.get("price_usd", course.get("price", 0)))
                        c_rating = float(course.get("rating", 0))
                        c_duration = float(course.get("duration_hours", 0))
                        c_skills = str(course.get("skills_covered", ""))[:80]
                        response_parts.append(
                            f"**{idx}. {course.get('title', 'Course')}**\n"
                            f"• 🏢 {course.get('platform', '')} — ⭐ {c_rating:.1f}/5"
                            f" • ⏱️ {c_duration:.0f}h — 💰 {'Free' if c_price == 0 else f'${c_price:.0f}'}"
                            f" • 🎯 {c_skills}\n"
                            f"• [🔗 Open Course]({course.get('url', '')})\n"
                        )

                    response_parts.append(
                        "\n---\n\n"
                        "**What's next?**\n"
                        "• 🎯 Click **View My Recommendations** below for ML-powered personalized picks\n"
                        "• 📊 Ask me to **compare** any of these courses\n"
                        "• 🛤️ Ask me to **build a learning path** for your career goal"
                    )

                    reasoning = [{"tool": "course_search (FAISS semantic)", "input": search_query, "output": f"Found {len(matched)} courses, showing top 5"}]
                    return "\n".join(response_parts), reasoning, True, profile
        except Exception as e:
            print(f"FAISS search failed, falling back to filter: {e}")

        # ── Step 2: Fallback — filter by subject + keyword matching ──
        filtered = courses_df.copy()

        # First try keyword matching on titles (more specific)
        if search_keywords:
            keyword_pattern = "|".join(re.escape(kw) for kw in search_keywords)
            keyword_filtered = filtered[filtered["title"].str.contains(keyword_pattern, case=False, na=False)]
            if len(keyword_filtered) >= 3:
                filtered = keyword_filtered
            elif subject:
                # Fall back to subject filter but still prefer keyword matches
                subject_filtered = filtered[filtered["subject"] == subject]
                if not subject_filtered.empty:
                    # Within the subject, prioritize keyword matches
                    kw_in_subject = subject_filtered[subject_filtered["title"].str.contains(keyword_pattern, case=False, na=False)]
                    if not kw_in_subject.empty:
                        filtered = kw_in_subject
                    else:
                        filtered = subject_filtered

        elif subject:
            subject_filtered = filtered[filtered["subject"] == subject]
            if not subject_filtered.empty:
                filtered = subject_filtered

        # Apply level filter
        if level and not filtered.empty:
            level_filtered = filtered[filtered["difficulty"] == level]
            if not level_filtered.empty:
                filtered = level_filtered

        top_courses = filtered.nlargest(5, "rating") if not filtered.empty else courses_df.nlargest(5, "rating")

        # Build display topic from keywords
        display_topic = " ".join(w.capitalize() for w in search_keywords[:3]) if search_keywords else subject
        if not display_topic:
            display_topic = subject or "Recommended"

        response_parts = [f"## 🔍 Top {display_topic} ({level}) Courses\n"]
        for idx, (_, course) in enumerate(top_courses.iterrows(), 1):
            c_price = float(course.get("price", 0))
            c_rating = float(course.get("rating", 0))
            response_parts.append(
                f"**{idx}. {course.get('title', 'Course')}**\n"
                f"• 🏢 {course.get('platform', '')} — ⭐ {c_rating:.1f}/5\n"
                f"• ⏱️ {float(course.get('duration_hours', 0)):.0f}h — 💰 {'Free' if c_price == 0 else f'${c_price:.0f}'}\n"
                f"• 🎯 {str(course.get('skills_covered', ''))[:70]}\n"
                f"• [🔗 Open Course]({course.get('url', '')})\n"
            )

        response_parts.append(
            "\n---\n\n"
            "**What's next?**\n"
            "• 🎯 Click **View My Recommendations** below for ML-powered personalized picks\n"
            "• 📊 Ask me to **compare** any of these courses\n"
            "• 🛤️ Ask me to **build a learning path** for your career goal"
        )

        reasoning = [{"tool": "course_search (built-in)", "input": f"subject={subject}, level={level}, keywords={search_keywords}", "output": f"Found {len(filtered)} courses, showing top 5"}]
        return "\n".join(response_parts), reasoning, True, profile

    except Exception:
        return f"I found that you're interested in **{profile.get('preferred_subject')}** ({profile.get('preferred_level')})! 🎯\n\nHead to the **Recommendations** page for personalized results!", [], True, profile


def generate_course_explanation_agent(course_data: Dict, user_profile: Dict) -> str:
    """Generate a course explanation using the agent."""
    agent_executor, error = get_agent()

    if agent_executor:
        try:
            query = json.dumps({
                "course_title": course_data.get("title", course_data.get("Title", "")),
                "preferred_subject": user_profile.get("preferred_subject", ""),
                "preferred_level": user_profile.get("preferred_level", "Beginner"),
                "primary_goal": user_profile.get("primary_goal", "Skill Improvement"),
            })
            result = agent_executor.invoke({
                "input": f"Explain why this course is recommended: {query}",
                "chat_history": "No previous conversation.",
            })
            return result.get("output", "This course is a great match for your profile.")
        except Exception as e:
            print(f"Explanation agent error: {e}")

    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-2.0-flash")
            title = course_data.get("title", course_data.get("Title", "This course"))
            prompt = f"In 2-3 sentences, explain why '{title}' is recommended for someone interested in {user_profile.get('preferred_subject', 'technology')} at the {user_profile.get('preferred_level', 'Beginner')} level."
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception:
            pass

    title = course_data.get("title", course_data.get("Title", "This course"))
    subject = user_profile.get("preferred_subject", "your interests")
    return f"{title} aligns with your interest in {subject} and matches your current skill level."


def get_memory_limit(is_registered: bool) -> int:
    """Get the message limit for the current user type."""
    return REGISTERED_USER_MAX_MESSAGES if is_registered else GUEST_MAX_MESSAGES


def check_memory_limit_reached(chat_history: Optional[List[Dict]], is_registered: bool) -> Tuple[bool, str]:
    """Check if the user has reached their memory limit and return a message if so."""
    if not chat_history:
        return False, ""

    limit = get_memory_limit(is_registered)
    current = len(chat_history)

    if current >= limit:
        if is_registered:
            return True, (
                "⚠️ You've reached the maximum of **40 messages** (20 exchanges) for this chat session. "
                "Please start a **New Chat** to continue our conversation!"
            )
        else:
            return True, (
                "⚠️ You've reached the maximum of **20 messages** (10 exchanges) for guest users.\n\n"
                "**💡 Tip:** Register for a free account to get **40 messages** (20 exchanges) per chat session "
                "and save your conversation history!\n\n"
                "Please start a **New Chat** to continue."
            )
    return False, ""

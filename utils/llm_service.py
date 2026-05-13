"""
CourseCompass — LLM Service (Upgraded)
Integrates LangChain AI Agent with Gemini fallback.
Provides: intent parsing, chat response, course explanations.
"""

import os
import json
from typing import Dict, Any, Optional, List, Tuple
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY")

if API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=API_KEY)
    except Exception:
        pass

MODEL_NAME = 'gemini-2.0-flash'


def parse_user_intent(user_text: str) -> Dict[str, Any]:
    """Parse natural language into a structured user profile."""
    default_profile = {
        'preferred_subject': 'Machine Learning',
        'preferred_level': 'Beginner',
        'weekly_hours': 5,
        'primary_goal': 'Skill Improvement',
        'learner_id': None,
    }

    # Try LangChain agent first
    if OPENAI_KEY:
        try:
            from utils.ai_agent import _extract_profile_from_response
            profile = _extract_profile_from_response("", user_text)
            if profile:
                return profile
        except Exception:
            pass

    # Gemini parsing
    if API_KEY:
        try:
            import google.generativeai as genai
            model = genai.GenerativeModel(MODEL_NAME)
            prompt = f"""Extract learning preferences from: "{user_text}"
            Return JSON: {{"subject":"...","level":"Beginner/Intermediate/Advanced","weekly_hours":5,"goal":"...","skill_progression":"Stay at my level"}}
            Output ONLY valid JSON."""
            
            response = model.generate_content(prompt)
            text = response.text.strip()
            if text.startswith('```json'): text = text[7:]
            if text.startswith('```'): text = text[3:]
            if text.endswith('```'): text = text[:-3]
            
            parsed = json.loads(text.strip())
            parsed['learner_id'] = None
            parsed['preferred_subject'] = parsed.get('subject')
            parsed['preferred_level'] = parsed.get('level', 'Beginner')
            parsed['primary_goal'] = parsed.get('goal')
            if parsed.get('preferred_level') not in ["Beginner", "Intermediate", "Advanced"]:
                parsed['preferred_level'] = 'Beginner'
            return parsed
        except Exception as e:
            print(f"LLM Parsing Error: {e}")

    # Simple fallback
    text_lower = user_text.lower()
    subjects = {
        "python": "Data Science", "data science": "Data Science",
        "machine learning": "Machine Learning", "ml": "Machine Learning",
        "web": "Web Development", "cloud": "Cloud Computing",
        "security": "Cybersecurity", "mobile": "Mobile Development",
        "business": "Business", "design": "Design",
    }
    for kw, subj in subjects.items():
        if kw in text_lower:
            default_profile['preferred_subject'] = subj
            break

    if "advanced" in text_lower:
        default_profile['preferred_level'] = 'Advanced'
    elif "intermediate" in text_lower:
        default_profile['preferred_level'] = 'Intermediate'

    return default_profile


def generate_chat_response(chat_history: List[Dict]) -> Tuple[str, bool, Optional[Dict]]:
    """
    Multi-turn chat using LangChain Agent with Gemini fallback.
    Returns: (bot_response, is_profile_ready, profile_dict)
    """
    user_text = chat_history[-1]["content"] if chat_history else ""

    # Try LangChain Agent
    if OPENAI_KEY:
        try:
            from utils.ai_agent import agent_chat
            response, reasoning, is_ready, profile = agent_chat(user_text, chat_history)
            return response, is_ready, profile
        except Exception as e:
            print(f"Agent chat error: {e}")

    # Gemini fallback
    if API_KEY:
        try:
            import google.generativeai as genai
            model = genai.GenerativeModel(MODEL_NAME)

            history_text = ""
            for msg in chat_history:
                role = "AI Coach" if msg["role"] == "assistant" else "Student"
                history_text += f"{role}: {msg['content']}\n"

            prompt = f"""You are CourseCompass AI, an elite learning coach.
Gather: 1) Subject 2) Level 3) Weekly hours 4) Goal

Conversation: {history_text}

If you have all 4, reply with JSON: {{"ready":true,"profile":{{"subject":"...","level":"...","weekly_hours":5,"goal":"...","skill_progression":"Stay at my level"}}}}
Otherwise, ask a follow-up question."""

            response = model.generate_content(prompt)
            text = response.text.strip().replace("```json", "").replace("```", "").strip()

            if text.startswith("{") and "ready" in text:
                try:
                    data = json.loads(text)
                    if data.get("ready"):
                        profile = data.get("profile", {})
                        profile["learner_id"] = None
                        profile["preferred_subject"] = profile.get("subject")
                        profile["preferred_level"] = profile.get("level")
                        profile["primary_goal"] = profile.get("goal")
                        return "Perfect! Building your curriculum...", True, profile
                except json.JSONDecodeError:
                    pass

            return text, False, None
        except Exception as e:
            print(f"Gemini error: {e}")

    # Ultimate fallback
    if len(chat_history) > 3 or len(user_text) > 50:
        profile = parse_user_intent(user_text)
        return "Got it! Generating your recommendations...", True, profile

    return "Tell me: what subject interests you, and what's your current skill level?", False, None


def generate_course_explanation(course_data: Dict[str, Any], user_profile: Dict[str, Any]) -> str:
    """Generate explanation using Agent or Gemini or heuristic."""
    
    # Try SHAP explainer first
    try:
        from models.explainability import RecommendationExplainer
        explainer = RecommendationExplainer()
        features = {f: float(course_data.get(f, 0.5)) for f in explainer.FEATURE_NAMES}
        exp = explainer.explain_single(features, user_profile)
        return exp.get("explanation", "")
    except Exception:
        pass

    # Gemini explanation
    if API_KEY:
        try:
            import google.generativeai as genai
            model = genai.GenerativeModel(MODEL_NAME)
            prompt = f"""Write 2 sentences explaining why this course matches this learner:
            Learner: {user_profile.get('preferred_subject')} interest, {user_profile.get('preferred_level')} level
            Course: {course_data.get('Title', course_data.get('title', 'This course'))}
            Be specific and encouraging."""
            
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception:
            pass

    # Fallback
    title = course_data.get('Title', course_data.get('title', 'This course'))
    subject = user_profile.get('preferred_subject', 'your interests')
    return f"{title} aligns with your interest in {subject} and matches your current skill level."

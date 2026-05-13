"""Test all API keys for CourseCompass"""
import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from dotenv import load_dotenv
load_dotenv()

results = {}

# Test 1: OpenAI API Key
print("=" * 50)
print("TEST 1: OpenAI API Key")
print("=" * 50)
try:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))
    r = llm.invoke("Say hello in one word")
    print("STATUS: ACTIVE [OK]")
    print(f"Response: {r.content[:100]}")
    results["OpenAI"] = "ACTIVE"
except Exception as e:
    err_str = str(e)
    if "insufficient_quota" in err_str or "429" in err_str:
        print("STATUS: EXPIRED / QUOTA EXCEEDED [FAIL]")
        print("Error: Your OpenAI API key has exceeded its quota. You need to add billing/credits.")
        results["OpenAI"] = "QUOTA EXCEEDED"
    elif "401" in err_str or "invalid" in err_str.lower():
        print("STATUS: INVALID KEY [FAIL]")
        results["OpenAI"] = "INVALID"
    else:
        print("STATUS: FAILED [FAIL]")
        print(f"Error: {err_str[:200]}")
        results["OpenAI"] = "FAILED"

# Test 2: Tavily API Key
print()
print("=" * 50)
print("TEST 2: Tavily API Key")
print("=" * 50)
try:
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = client.search(query="test query", max_results=1)
    num_results = len(response.get("results", []))
    print("STATUS: ACTIVE [OK]")
    print(f"Results: {num_results} results returned")
    results["Tavily"] = "ACTIVE"
except Exception as e:
    err_str = str(e)
    if "401" in err_str or "invalid" in err_str.lower() or "unauthorized" in err_str.lower():
        print("STATUS: INVALID KEY [FAIL]")
        results["Tavily"] = "INVALID"
    elif "429" in err_str or "quota" in err_str.lower() or "limit" in err_str.lower():
        print("STATUS: QUOTA EXCEEDED [FAIL]")
        results["Tavily"] = "QUOTA EXCEEDED"
    else:
        print(f"STATUS: FAILED [FAIL]")
        print(f"Error: {err_str[:200]}")
        results["Tavily"] = "FAILED"

# Test 3: OpenWeatherMap API Key (from notebook)
print()
print("=" * 50)
print("TEST 3: OpenWeatherMap API Key")
print("=" * 50)
try:
    import urllib.request
    import json
    api_key = "4c0113d32192a14b56b2cbe7e2c88ea1"
    url = f"https://api.openweathermap.org/data/2.5/weather?q=Colombo&appid={api_key}&units=metric"
    req = urllib.request.urlopen(url, timeout=10)
    data = json.loads(req.read())
    temp = data["main"]["temp"]
    weather = data["weather"][0]["description"]
    print("STATUS: ACTIVE [OK]")
    print(f"Colombo: {temp}C, {weather}")
    results["OpenWeatherMap"] = "ACTIVE"
except Exception as e:
    err_str = str(e)
    if "401" in err_str:
        print("STATUS: INVALID KEY [FAIL]")
        results["OpenWeatherMap"] = "INVALID"
    else:
        print(f"STATUS: FAILED [FAIL]")
        print(f"Error: {err_str[:200]}")
        results["OpenWeatherMap"] = "FAILED"

# Test 4: Gemini API Key
print()
print("=" * 50)
print("TEST 4: Gemini API Key")
print("=" * 50)
gemini_key = os.getenv("GEMINI_API_KEY", "")
if not gemini_key:
    print("STATUS: NOT CONFIGURED [WARN]")
    print("No Gemini API key in .env file")
    results["Gemini"] = "NOT CONFIGURED"
else:
    try:
        import google.generativeai as genai
        genai.configure(api_key=gemini_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        r = model.generate_content("Say hello in one word")
        print("STATUS: ACTIVE [OK]")
        print(f"Response: {r.text[:100]}")
        results["Gemini"] = "ACTIVE"
    except Exception as e:
        print(f"STATUS: FAILED [FAIL]")
        print(f"Error: {str(e)[:200]}")
        results["Gemini"] = "FAILED"

print()
print("=" * 50)
print("FINAL REPORT")
print("=" * 50)
for k, v in results.items():
    if "ACTIVE" in v:
        icon = "[OK]"
    elif "NOT" in v:
        icon = "[WARN]"
    else:
        icon = "[FAIL]"
    print(f"  {icon} {k}: {v}")

print()
print("RECOMMENDATION:")
if results.get("OpenAI") != "ACTIVE":
    print("  -> OpenAI key is NOT working. The AI Agent relies on this for tool-calling.")
    print("     You need to add credits at https://platform.openai.com/account/billing")
    print("     OR switch fully to Gemini as the primary LLM.")
if results.get("Tavily") == "ACTIVE":
    print("  -> Tavily (web search) is working! Real-time search will work.")
if results.get("OpenWeatherMap") == "ACTIVE":
    print("  -> OpenWeatherMap is working! Weather queries will work.")
if results.get("Gemini") == "NOT CONFIGURED":
    print("  -> Gemini is not configured. Add GEMINI_API_KEY to .env for fallback AI.")

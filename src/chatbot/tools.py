from typing import Any
from langchain_core.tools import tool
import httpx
import json


@tool
def get_current_weather(location: str) -> str:
    """Get the current weather for a given location."""
    # Using a free weather API - in production, use a proper API key
    try:
        url = f"https://wttr.in/{location}?format=j1"
        response = httpx.get(url, timeout=10.0)
        if response.status_code == 200:
            data = response.json()
            current = data.get("current_condition", [{}])[0]
            temp_c = current.get("temp_C", "N/A")
            temp_f = current.get("temp_F", "N/A")
            condition = current.get("weatherDesc", [{}])[0].get("value", "Unknown")
            humidity = current.get("humidity", "N/A")
            return f"Weather in {location}: {condition}, {temp_c}°C/{temp_f}°F, Humidity: {humidity}%"
        return f"Could not fetch weather for {location}"
    except Exception as e:
        return f"Error fetching weather: {str(e)}"


@tool
def search_web(query: str) -> str:
    """Search the web for information. Returns a summary of search results."""
    # Using DuckDuckGo HTML scraping as a simple search
    # In production, use a proper search API like SerpAPI, Tavily, or Google Custom Search
    try:
        url = "https://html.duckduckgo.com/html/"
        params = {"q": query}
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        response = httpx.post(url, data=params, headers=headers, timeout=10.0)
        if response.status_code == 200:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(response.text, "html.parser")
            results = soup.find_all("a", class_="result__snippet")[:3]
            snippets = [r.get_text(strip=True) for r in results]
            if snippets:
                return "Search results:\n" + "\n\n".join(snippets)
            return "No results found"
        return "Search request failed"
    except Exception as e:
        return f"Error searching: {str(e)}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    try:
        # Only allow safe mathematical operations
        allowed_names = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow, "divmod": divmod
        }
        # Evaluate with restricted globals
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {result}"
    except Exception as e:
        return f"Error calculating: {str(e)}"


@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current time in a specified timezone."""
    from datetime import datetime
    import pytz
    try:
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        return f"Current time in {timezone}: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"
    except Exception:
        # Fallback to UTC
        now = datetime.utcnow()
        return f"Current time in UTC: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}"


# List of all available tools
TOOLS = [
    get_current_weather,
    search_web,
    calculate,
    get_current_time,
]
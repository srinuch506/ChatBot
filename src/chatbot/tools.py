import ast
import operator
from typing import Any
from langchain_core.tools import tool
import httpx
import json


# The calculator walks the syntax tree and allows only what is listed here.
# eval() is not used: the expression comes from the model, so it is untrusted.
MAX_EXPRESSION_LENGTH = 200
MAX_MAGNITUDE = 10**100
MAX_EXPONENT = 1000


def _power(base, exponent):
    if abs(exponent) > MAX_EXPONENT:
        raise ValueError("exponent is too large")
    return pow(base, exponent)


def _round(number, digits=None):
    if digits is not None and abs(digits) > 100:
        raise ValueError("too many digits")
    return round(number, digits)


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": abs, "round": _round, "min": min, "max": max,
    "sum": sum, "pow": _power, "divmod": divmod,
}


def _check(value):
    """Allow only numbers, and tuples of them, within a sensible size."""
    if isinstance(value, tuple):
        return tuple(_check(item) for item in value)
    if type(value) not in (int, float) or abs(value) > MAX_MAGNITUDE:
        raise ValueError("value is not a number or is too large")
    return value


def _evaluate(node):
    if isinstance(node, ast.Constant):
        return _check(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        # Without this, (1,) * 10**9 would build a huge tuple
        if isinstance(left, tuple) or isinstance(right, tuple):
            raise ValueError("operators work on numbers only")
        return _check(_BINARY_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _check(_UNARY_OPERATORS[type(node.op)](_evaluate(node.operand)))
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_evaluate(item) for item in node.elts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        args = [_evaluate(arg) for arg in node.args]
        return _check(_FUNCTIONS[node.func.id](*args))
    raise ValueError("only arithmetic is supported")


def safe_eval(expression: str):
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("expression is too long")
    return _evaluate(ast.parse(expression.strip(), mode="eval").body)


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
    """Evaluate an arithmetic expression, e.g. "2 * (3 + 4)" or "round(10 / 3, 2)".

    Supports + - * / // % ** and abs, round, min, max, sum, pow, divmod.
    """
    try:
        return f"Result: {safe_eval(expression)}"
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
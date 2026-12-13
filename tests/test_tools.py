import pytest

from chatbot.tools import calculate, safe_eval


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("23 * 47", 1081),
        ("2 * (3 + 4) - 1", 13),
        ("-7 // 2", -4),
        ("2 ** 10", 1024),
        ("round(10 / 3, 2)", 3.33),
        ("sum([1, 2, 3])", 6),
        ("max(4, 9)", 9),
        ("divmod(17, 5)", (3, 2)),
    ],
)
def test_arithmetic(expression, expected):
    assert safe_eval(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo hi')",
        "().__class__.__bases__",
        "open('.env').read()",
        "'a' * 10",
        "(1,) * 1000000000",
        "9 ** 9 ** 9",
        "pow(10, 100000000)",
        "round(5, -100000000)",
        "1" * 500,
    ],
)
def test_rejects_unsafe_input(expression):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(expression)


def test_tool_reports_errors_as_text():
    assert calculate.invoke({"expression": "1 / 0"}).startswith("Error calculating")

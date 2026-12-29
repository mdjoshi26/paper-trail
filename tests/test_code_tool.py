from app.code_tool import inspect_code


def test_python_static_inspection() -> None:
    inspection = inspect_code("""Review this:\n```python\ndef f(x):\n    return eval(x)\n```""")
    assert inspection.valid
    assert any("dangerous" in fact.lower() for fact in inspection.facts)


def test_python_syntax_error() -> None:
    inspection = inspect_code("""```python\ndef broken(:\n    pass\n```""")
    assert not inspection.valid
    assert inspection.error


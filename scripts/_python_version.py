import sys


def require_chromadb_compatible_python() -> None:
    """chromadb 1.2.1 relies on pydantic v1, which does not run on Python 3.14+."""
    if sys.version_info >= (3, 14):
        raise SystemExit(
            f"This script needs Python 3.12 or 3.13 (chromadb does not support "
            f"{sys.version_info.major}.{sys.version_info.minor}).\n"
            f"Current interpreter: {sys.executable}\n"
            "Run it with the 3.12 environment instead, for example:\n"
            f"    .venv312/bin/python -m {sys.modules['__main__'].__spec__.name}"
        )

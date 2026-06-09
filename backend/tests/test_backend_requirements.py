from pathlib import Path


def test_backend_requirements_include_openai_client():
    requirements = Path("backend/requirements.txt").read_text()

    assert "openai" in requirements.lower()

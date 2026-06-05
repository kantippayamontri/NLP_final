import subprocess
import sys
from pathlib import Path


def test_audit_caption_verbs_resolves_project_relative_path():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "audit_caption_verbs.py"],
        cwd=repo_root / "scripts",
        capture_output=True,
        text=True,
        check=True,
    )

    assert "cleaning\t" in result.stdout

from collections import Counter
from pathlib import Path
import json
import re


TOKEN_RE = re.compile(r"[A-Za-z']+")
ACTION_WORDS = {
    "drink", "drinking", "write", "writing", "read", "reading",
    "wash", "washing", "clean", "cleaning", "play", "playing",
    "draw", "drawing", "look", "looking", "stand", "standing",
    "hold", "holding", "sit", "sitting", "walk", "walking",
}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    caption_dir = repo_root / "test_nlp_project/captions"
    if not caption_dir.exists():
        raise SystemExit(f"Caption directory not found: {caption_dir}")
    counts = Counter()

    for path in sorted(caption_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        for item in payload:
            for token in TOKEN_RE.findall(item["text"].lower()):
                if token in ACTION_WORDS:
                    counts[token] += 1

    for word, count in counts.most_common():
        print(f"{word}\t{count}")


if __name__ == "__main__":
    main()

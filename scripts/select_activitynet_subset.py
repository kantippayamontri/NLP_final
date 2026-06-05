# Usage:
#     python scripts/select_activitynet_subset.py --annotations data/activitynet/activity_net.v1-2.min.json --output artifacts/manifest.json
#     python scripts/select_activitynet_subset.py --annotations data/activitynet/activity_net.v1-2.min.json --output artifacts/manifest.json --max-items 50
import json
from pathlib import Path


def build_validation_manifest(annotation_path: Path, output_path: Path, max_items: int = 20) -> list[dict[str, object]]:
    payload = json.loads(annotation_path.read_text())
    manifest: list[dict[str, object]] = []
    for video_id, record in payload.get("database", {}).items():
        if record.get("subset") != "validation":
            continue
        manifest.append(
            {
                "video_id": video_id,
                "subset": record.get("subset"),
                "annotations": record.get("annotations", []),
            }
        )
        if len(manifest) >= max_items:
            break
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a validation subset manifest from ActivityNet annotations")
    parser.add_argument("--annotations", type=Path, required=True, help="Path to activity_net.v1-2.min.json")
    parser.add_argument("--output", type=Path, required=True, help="Output manifest JSON path")
    parser.add_argument("--max-items", type=int, default=20, help="Maximum number of validation videos to include")
    args = parser.parse_args()

    build_validation_manifest(args.annotations, args.output, max_items=args.max_items)

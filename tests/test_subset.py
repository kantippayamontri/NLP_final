import json
from pathlib import Path


def test_select_activitynet_subset_filters_validation_records(tmp_path: Path):
    annotation_path = tmp_path / "activity_net.v1-2.min.json"
    output_path = tmp_path / "selected_validation.json"
    annotation_path.write_text(
        json.dumps(
            {
                "database": {
                    "vid1": {"subset": "validation", "annotations": [{"label": "Walking the dog"}]},
                    "vid2": {"subset": "training", "annotations": [{"label": "Playing guitar"}]},
                }
            }
        )
    )

    from scripts.select_activitynet_subset import build_validation_manifest

    manifest = build_validation_manifest(annotation_path, output_path, max_items=1)
    assert manifest[0]["video_id"] == "vid1"

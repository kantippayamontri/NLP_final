# ActivityNet Setup

1. Download `activity_net.v1-2.min.json` from the official ActivityNet download page and place it in `data/activitynet/annotations/`.
2. Use the validation subset only for the first experiment pass.
3. Download or manually collect a small curated set of matching validation videos into `data/activitynet/videos/`.
4. If videos are missing, use the official missing-video request flow described on the ActivityNet site.
5. Run `python scripts/select_activitynet_subset.py --annotations data/activitynet/annotations/activity_net.v1-2.min.json --output data/activitynet/manifests/selected_validation.json --max-items 20`.

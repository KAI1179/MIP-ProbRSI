"""Select R2R train episodes before any rollouts."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def select(episodes, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    seen = set()
    ids = set()
    rows = sorted(episodes, key=lambda e: str(e["episode_id"]))
    rng.shuffle(rows)
    for ep in rows:
        eid = str(ep["episode_id"])
        if eid in ids:
            raise ValueError(f"duplicate episode ID {eid}")
        ids.add(eid)
        scene = Path(ep["scene_id"]).stem
        keys = {(scene, k, str(ep[k])) for k in ("trajectory_id", "path_id")
                if ep.get(k) is not None}
        if ep.get("reference_path"):
            path = json.dumps(ep["reference_path"], separators=(",", ":"))
            keys.add((scene, "geometry", hashlib.sha256(path.encode()).hexdigest()))
        if not keys:
            raise ValueError(f"no route identity for {eid}")
        duplicate = bool(seen & keys)
        seen.update(keys)
        if not duplicate:
            groups[scene].append({"episode_id": eid, "scene": scene})
    scenes = sorted(groups)
    rng.shuffle(scenes)
    cut = max(1, min(20, round(len(scenes) / 5)))
    result = []
    for pool, names, count in (("search", scenes[cut:], 80), ("dev", scenes[:cut], 20)):
        selected = 0
        while selected < count:
            available = [s for s in names if groups[s]]
            if not available:
                raise ValueError(f"not enough unique routes for {pool}")
            rng.shuffle(available)
            for scene in available[:count-selected]:
                result.append(dict(groups[scene].pop(), pool=pool))
                selected += 1
    return result

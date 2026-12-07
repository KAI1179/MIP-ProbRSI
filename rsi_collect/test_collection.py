import json
import tempfile
import unittest
from pathlib import Path

from rsi_collect.export import export_one
from rsi_collect.sample import select


class CollectionTests(unittest.TestCase):
    def test_scene_and_trajectory_split(self):
        eps = [dict(episode_id=f"{s}-{p}-{lang}", scene_id=f"{s}.glb",
                    trajectory_id=p, reference_path=[[0, p, 0], [1, p, 0]])
               for s in range(30) for p in range(8) for lang in range(3)]
        rows = select(eps, 1179)
        self.assertEqual(rows, select(list(reversed(eps)), 1179))
        self.assertEqual(len({r["episode_id"].rsplit("-", 1)[0] for r in rows}), 100)
        pools = [[r for r in rows if r["pool"] == p] for p in ("search", "dev")]
        self.assertEqual(list(map(len, pools)), [80, 20])
        self.assertTrue({r["scene"] for r in pools[0]}.isdisjoint(r["scene"] for r in pools[1]))

    def test_project_and_check_anchors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            raw = root / "private/runner"
            live = raw / "live_0"
            live.mkdir(parents=True)
            poses = root / "private/anchors/0/attempt/poses.jsonl"
            poses.parent.mkdir(parents=True)
            def write(path, rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            snaps = [dict(step=i, action=a, episode_id="12", position=[1, 2, 3])
                     for i, a in enumerate([None, 1, 0])]
            write(poses, snaps)
            write(live / "actions.log", [{"actions": [1, 0, 1], "executed": 2}])
            (live / "obs_0001_step000.png").write_bytes(b"frame")
            write(raw / "episode_0.jsonl", [{"kind": "episode_metrics", "metrics": {"spl": 1}},
                                            {"kind": "thinking", "text": "turn", "t": 1}])
            row = {"pool": "search", "episode_id": "12"}
            rec = dict(episode_id="12", instruction="turn", metrics={"success": 0, "spl": 1},
                       agent={"end_reason": "stop_called"})
            export_one(root, 0, row, rec)
            result = root / "exports/search/0"
            self.assertEqual(json.loads((result/"episode.json").read_text())["episode_metrics"], {"success": 0})
            self.assertNotIn("spl", (result/"events.jsonl").read_text())
            self.assertFalse((result/"poses.jsonl").exists())
            write(poses, snaps[:1] + snaps[2:])
            with self.assertRaisesRegex(ValueError, "sequence"):
                export_one(root, 0, row, rec)

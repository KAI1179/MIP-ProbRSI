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

    def test_export_keeps_available_frames_and_only_success_metric(self):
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
            primitive = poses.parent / "primitive_rgb"
            primitive.mkdir()
            for step in range(3):
                (primitive / f"{step:04d}.png").write_bytes(bytes([step]))
            events = []
            for i, step in enumerate(range(3), 1):
                uid = f"observe-{i}"
                png = (primitive / f"{step:04d}.png").read_bytes()
                (live / f"obs_{i:04d}_step{step:03d}.png").write_bytes(png)
                events.extend([dict(kind="tool_use", id=uid, name="observe", t=i),
                               dict(kind="tool_result", tool_use_id=uid, texts=["<image elided>"], t=i)])
            write(raw / "episode_0.jsonl", [{"kind": "episode_metrics", "metrics": {"spl": 1}},
                                            {"kind": "thinking", "text": "turn", "t": 1}, *events])
            row = {"pool": "search", "episode_id": "12"}
            rec = dict(episode_id="12", instruction="turn", metrics={"success": 0, "spl": 1},
                       agent={"end_reason": "stop_called"})
            export_one(root, 0, row, rec)
            result = root / "exports/search/0"
            self.assertEqual(json.loads((result/"episode.json").read_text())["episode_metrics"], {"success": 0})
            self.assertNotIn("spl", (result/"events.jsonl").read_text())
            self.assertFalse((result/"poses.jsonl").exists())
            self.assertEqual(sorted(p.name for p in (result/"primitive_rgb").iterdir()),
                             ["0000.png", "0001.png", "0002.png"])
            self.assertEqual(json.loads((result/"episode.json").read_text())["observation_frames"][1],
                             {"tool_use_id": "observe-2", "file": "obs_0002_step001.png", "step": 1})
            (live/"obs_0002_step001.png").unlink()
            (primitive/"0001.png").unlink()
            export_one(root, 0, dict(row, pool="dev"), rec)
            partial = root/"exports/dev/0"
            metadata = json.loads((partial/"episode.json").read_text())
            self.assertEqual(metadata["actions"], [1, 0])
            self.assertEqual([frame["tool_use_id"] for frame in metadata["observation_frames"]],
                             ["observe-1", "observe-3"])
            self.assertEqual(sorted(p.name for p in (partial/"primitive_rgb").iterdir()), ["0000.png", "0002.png"])
            tool_results = [event for line in (partial/"events.jsonl").read_text().splitlines()
                            if (event := json.loads(line))["kind"] == "tool_result"]
            self.assertEqual(len(tool_results), 3)
            self.assertNotIn("frame", tool_results[1])

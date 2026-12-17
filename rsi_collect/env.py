"""Trusted R2R collection service. Only the bare MCP tools face the navigator."""
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image

from exp_workspace.bareES.mcp.env import EmbodiedScoreEnv


class CollectionEnv(EmbodiedScoreEnv):
    name = "CollectionEnv"

    def __init__(self, manifest, audit, record_spl=False, **kwargs):
        super().__init__(**kwargs)
        self.record_spl = record_spl
        self.rows = json.loads(Path(manifest).read_text())["episodes"]
        self.audit = Path(audit)
        self.index = {}
        self.slot = None

    def configure(self, line, split, **kwargs):
        if (line, split) != ("vlnce-r2r", "train"):
            raise ValueError("collector requires R2R train")
        result = super().configure(line, split, **kwargs)
        episodes = self._mgr.episodes
        self.index = {str(e.episode_id): i for i, e in enumerate(episodes)}
        if len(self.index) != len(episodes):
            raise ValueError("ambiguous episode IDs")
        return result

    def place(self, index):
        row = self.rows[index]
        meta = super().place(self.index[row["episode_id"]])
        if (meta["episode_id"], Path(meta["scene_id"]).stem) != (row["episode_id"], row["scene"]):
            raise ValueError("train manifest and loaded episode disagree")
        self.slot = self.audit / str(index) / uuid4().hex
        (self.slot / "primitive_rgb").mkdir(parents=True)
        self._snapshot(None)
        return meta

    def _snapshot(self, action):
        m = self._mgr
        record = dict(m._get_agent_state_unlocked(), pitch=float(m._world.pitch()),
                      step=m._step_count, action=action, episode_id=str(m._base.episode.episode_id))
        with (self.slot / "poses.jsonl").open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        # Use the cached render from reset/step.
        rgb = (m._current_obs or {}).get("rgb")
        if rgb is not None:
            Image.fromarray(rgb).convert("RGB").save(self.slot / "primitive_rgb" / f"{m._step_count:04d}.png")

    def step(self, action):
        out = super().step(action)
        if "error" in out:
            raise RuntimeError(out["error"])
        self._snapshot(int(action))
        return {"terminated": out["terminated"], "truncated": out["truncated"], "info": {}}

    def observe(self):
        return {"rgb": super().observe()["rgb"]}

    def evaluate(self, **kwargs):
        metrics = super().evaluate(**kwargs)
        result = {"success": metrics.get("success")}
        if self.record_spl:
            result["spl"] = metrics["spl"]
        return result

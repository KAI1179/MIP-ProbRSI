"""Trusted, allowlist-only export. Analysts receive only a selected pool directory."""
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def export_one(root, slot, row, record, *, run_dir=None):
    raw = run_dir if run_dir is not None else root / "private" / "runner"
    live = raw / f"live_{slot}"
    if record["episode_id"] != row["episode_id"]:
        raise ValueError("runner identity mismatch")
    success = record["metrics"]["success"]
    if success not in (0, 1):
        raise ValueError("missing success")
    attempts = list((root / "private" / "anchors" / str(slot)).glob("*/poses.jsonl"))
    if len(attempts) != 1:
        raise ValueError("expected one placement in this collection run")
    actions = [pose["action"] for pose in lines(attempts[0]) if pose["step"] > 0]
    parent = root / "exports" / row["pool"]
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        dst = Path(tmp) / "episode"
        dst.mkdir()
        source = attempts[0].parent / "primitive_rgb"
        (dst / "primitive_rgb").mkdir()
        for frame in source.glob("*.png"):
            shutil.copyfile(frame, dst / "primitive_rgb" / frame.name)

        frames = {}
        for frame in live.glob("obs_*.png"):
            match = re.fullmatch(r"obs_(\d+)_step(\d+)\.png", frame.name)
            if match:
                frames[int(match[1])] = {"file": frame.name, "step": int(match[2])}
                shutil.copyfile(frame, dst / frame.name)
        observation = 0
        mapping = []
        with (dst / "events.jsonl").open("w") as f:
            for event in lines(raw / f"episode_{slot}.jsonl"):
                kind = event["kind"]
                if kind in ("thinking", "assistant_text"):
                    data = {"text": event["text"]}
                elif kind == "tool_use":
                    name = event["name"].split("__")[-1]
                    if name not in ("observe", "step"):
                        continue
                    data = {"name": name, "id": event["id"]}
                    if name == "step":
                        data["actions"] = event["input"].get("actions")
                elif kind == "tool_result":
                    # The bare bridge has projected all responses before SDK logging.
                    data = {"tool_use_id": event["tool_use_id"], "texts": event["texts"]}
                    if "<image elided>" in data["texts"]:
                        observation += 1
                        if observation in frames:
                            data["frame"] = frames[observation]
                            mapping.append({"tool_use_id": data["tool_use_id"], **data["frame"]})
                elif kind == "system_init":
                    data = {"model": event.get("model")}
                else:
                    continue
                f.write(json.dumps(dict(data, t=event["t"], kind=kind)) + "\n")
        metadata = dict(slot=slot, episode_id=row["episode_id"], instruction=record["instruction"],
                        actions=actions, observation_frames=mapping, end_reason=record["agent"]["end_reason"],
                        episode_metrics={"success": int(success)})
        (dst / "episode.json").write_text(json.dumps(metadata, indent=2))
        dst.rename(parent / str(slot))

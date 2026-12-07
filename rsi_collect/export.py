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


def export_one(root, slot, row, record):
    raw = root / "private" / "runner"
    live = raw / f"live_{slot}"
    if record["episode_id"] != row["episode_id"]:
        raise ValueError("runner identity mismatch")
    success = record["metrics"]["success"]
    if success not in (0, 1):
        raise ValueError("missing success")
    attempts = list((root / "private" / "anchors" / str(slot)).glob("*/poses.jsonl"))
    if len(attempts) != 1:
        raise ValueError("expected one placement in this collection run")
    count = 0
    actions = []
    for pose in lines(attempts[0]):
        if pose["step"] != count or pose["episode_id"] != row["episode_id"]:
            raise ValueError("snapshot sequence mismatch")
        if count:
            actions.append(pose["action"])
        count += 1
    if not count:
        raise ValueError("missing reset snapshot")
    parent = root / "exports" / row["pool"]
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        dst = Path(tmp) / "episode"
        dst.mkdir()
        with (dst / "events.jsonl").open("w") as f:
            for event in lines(raw / f"episode_{slot}.jsonl"):
                kind = event["kind"]
                if kind in ("thinking", "assistant_text"):
                    data = {"text": event["text"]}
                elif kind == "tool_use":
                    name = event["name"].split("__")[-1]
                    if name not in ("observe", "step"):
                        raise ValueError("unexpected tool")
                    data = {"name": name, "id": event["id"]}
                    if name == "step":
                        data["actions"] = event["input"]["actions"]
                elif kind == "tool_result":
                    # The bare bridge has projected all responses before SDK logging.
                    data = {"tool_use_id": event["tool_use_id"], "texts": event["texts"]}
                elif kind == "system_init":
                    data = {"model": event.get("model")}
                else:
                    continue
                f.write(json.dumps(dict(data, t=event["t"], kind=kind)) + "\n")
        frames = sorted(live.glob("obs_*.png"))
        if not frames:
            raise ValueError("missing RGB observations")
        for i, frame in enumerate(frames, 1):
            m = re.fullmatch(r"obs_(\d+)_step(\d+)\.png", frame.name)
            if not m or int(m[1]) != i or int(m[2]) > len(actions):
                raise ValueError("frame alignment mismatch")
            shutil.copyfile(frame, dst / frame.name)
        batches = []
        for event in lines(live / "actions.log") if (live / "actions.log").exists() else ():
            if "actions" in event and "executed" in event:
                batches.extend(event["actions"][:event["executed"]])
        if batches != actions:
            raise ValueError("recorded batches disagree with primitive snapshots")
        metadata = dict(slot=slot, episode_id=row["episode_id"], instruction=record["instruction"],
                        actions=actions, end_reason=record["agent"]["end_reason"],
                        episode_metrics={"success": int(success)})
        (dst / "episode.json").write_text(json.dumps(metadata, indent=2))
        dst.rename(parent / str(slot))

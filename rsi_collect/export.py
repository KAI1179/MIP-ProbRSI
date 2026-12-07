"""Trusted, allowlist-only export. Analysts receive only a selected pool directory."""
import json
import hashlib
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image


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
        source = attempts[0].parent / "primitive_rgb"
        expected = {f"{i:04d}.png" for i in range(count)}
        if {p.name for p in source.glob("*.png")} != expected:
            raise ValueError("incomplete primitive RGB sequence")
        (dst / "primitive_rgb").mkdir()
        for name in sorted(expected):
            copy_png(source / name, dst / "primitive_rgb" / name)
        frames = sorted(live.glob("obs_*.png"))
        pending = {}
        used_ids = set()
        mapping = []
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
                    if event["id"] in used_ids:
                        raise ValueError("duplicate tool use ID")
                    if name == "observe" and "observe" in pending.values():
                        raise ValueError("ambiguous overlapping observations")
                    used_ids.add(event["id"])
                    pending[event["id"]] = name
                    if name == "step":
                        data["actions"] = event["input"]["actions"]
                elif kind == "tool_result":
                    # The bare bridge has projected all responses before SDK logging.
                    data = {"tool_use_id": event["tool_use_id"], "texts": event["texts"]}
                    name = pending.pop(event["tool_use_id"], None)
                    if name is None:
                        raise ValueError("unmatched tool result")
                    images = event["texts"].count("<image elided>")
                    if images != int(name == "observe") or len(event.get("image_sha256", [])) != images:
                        raise ValueError("tool image count mismatch")
                    if images:
                        i = len(mapping)
                        if i >= len(frames):
                            raise ValueError("missing tool RGB frame")
                        frame = frames[i]
                        m = re.fullmatch(r"obs_(\d+)_step(\d+)\.png", frame.name)
                        if not m or int(m[1]) != i + 1 or int(m[2]) >= count:
                            raise ValueError("frame alignment mismatch")
                        if hashlib.sha256(frame.read_bytes()).hexdigest() != event["image_sha256"][0]:
                            raise ValueError("tool RGB content mismatch")
                        with Image.open(frame) as observed, Image.open(source / f"{int(m[2]):04d}.png") as actual:
                            if observed.size != actual.size or observed.convert("RGB").tobytes() != actual.tobytes():
                                raise ValueError("tool RGB disagrees with primitive step")
                        copy_png(frame, dst / frame.name)
                        data["frame"] = {"file": frame.name, "step": int(m[2])}
                        mapping.append({"tool_use_id": event["tool_use_id"], **data["frame"]})
                elif kind == "system_init":
                    data = {"model": event.get("model")}
                else:
                    continue
                f.write(json.dumps(dict(data, t=event["t"], kind=kind)) + "\n")
        if pending or len(mapping) != len(frames):
            raise ValueError("unmatched tool call or RGB frame")
        batches = []
        for event in lines(live / "actions.log") if (live / "actions.log").exists() else ():
            if "actions" in event and "executed" in event:
                batches.extend(event["actions"][:event["executed"]])
        if batches != actions:
            raise ValueError("recorded batches disagree with primitive snapshots")
        metadata = dict(slot=slot, episode_id=row["episode_id"], instruction=record["instruction"],
                        actions=actions, observation_frames=mapping, end_reason=record["agent"]["end_reason"],
                        episode_metrics={"success": int(success)})
        (dst / "episode.json").write_text(json.dumps(metadata, indent=2))
        dst.rename(parent / str(slot))


def copy_png(source, target):
    with Image.open(source) as image:
        if image.format != "PNG":
            raise ValueError(f"invalid PNG: {source.name}")
        image.load()
    shutil.copyfile(source, target)

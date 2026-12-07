"""Run from the MIP repository root: python -m rsi_collect.run --help."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from .export import export_one
from .sample import select


def main():
    parser = argparse.ArgumentParser(description="Collect scene-disjoint 80/20 R2R train rollouts")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this invocation")
    parser.add_argument("--seed", type=int, default=1179)
    parser.add_argument("--port", type=int, default=9420)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--slots", help="optional comma-separated manifest slots for targeted reruns")
    args = parser.parse_args()
    root = args.output.resolve()
    dataset = Path(os.environ.get("EMBODIEDSCORE_DATA_ROOT", "data/embodiedscore/datasets"))
    train = dataset / "vlnce/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz"
    with gzip.open(train, "rt") as f:
        rows = select(json.load(f)["episodes"], args.seed)
    slots = sorted({int(i) for i in args.slots.split(",")}) if args.slots else list(range(100))
    if not slots or min(slots) < 0 or max(slots) >= 100:
        parser.error("slots must be in 0..99")
    if not args.manifest_only:
        if not os.environ.get("ANTHROPIC_BASE_URL") or not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            parser.error("set ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN for the DeepSeek CC endpoint")
        if os.environ.get("CODING_AGENT_ALLOW_API_KEY") == "1" and os.environ.get("ANTHROPIC_API_KEY"):
            parser.error("unset conflicting ANTHROPIC_API_KEY in the collection shell")
    root.mkdir(parents=True, exist_ok=False)
    private = root / "private"
    private.mkdir(mode=0o700)
    manifest = private / "manifest.json"
    manifest.write_text(json.dumps({"seed": args.seed, "sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
                                    "episodes": rows}, indent=2))
    print(f"Frozen manifest: {manifest}", flush=True)
    if args.manifest_only:
        return

    import runner
    from core import envserver

    app = runner.compose_app("std_r2r_es_bareES", [
        "harness=cc", "model=deepseek-flash", "+models.deepseek-flash.cc.id=deepseek-flash",
    ])
    app["task"].update(split="train", require=[str(train.resolve())])
    run_dir = private / "runner"
    app["run"].update(name="rsi_train_baseline", dir=str(run_dir),
                      episodes=",".join(map(str, slots)), workers=16)
    app["run"]["retry"]["max_attempts"] = 1
    env = dict(app["env"], _target_="rsi_collect.env.CollectionEnv",
               manifest=str(manifest), audit=str(private / "anchors"))
    handles = []
    try:
        for i in range(16):
            port = args.port + i
            handles.append(envserver.launch(dict(env, gpu_id=i % 8), port, private / f"server-{i}.log"))
        envserver.wait_healthy(handles, timeout_s=600)
        app["run"]["servers"] = [h.url for h in handles]
        runner.run(app)
    finally:
        for handle in handles:
            handle.stop()
    records = {r["index"]: r for r in json.loads((run_dir / "summary.json").read_text())["episodes"]}
    failed = []
    for slot in slots:
        try:
            record = records[slot]
            if not runner.is_scored(record) or record.get("error") not in (None, "", "max_turns"):
                raise ValueError(f"runner outcome: {record.get('error')}")
            export_one(root, slot, rows[slot], record)
        except (KeyError, ValueError, OSError) as exc:
            print(f"Slot {slot} incomplete: {exc}")
            failed.append(slot)
    if failed:
        raise SystemExit("Retry into a new output directory with --slots " + ",".join(map(str, failed)))


if __name__ == "__main__":
    main()

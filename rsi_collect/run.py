"""Run from the MIP repository root: python -m rsi_collect.run --help."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

from .export import export_one
from .sample import select


GPU_COUNT = 8


def main():
    parser = argparse.ArgumentParser(description="Collect scene-disjoint 80/20 R2R train rollouts")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this invocation")
    parser.add_argument("--model", help="model ID accepted by the configured endpoint (default: deepseek-flash)")
    parser.add_argument("--seed", type=int, default=1179)
    parser.add_argument("--port", type=int, default=9420)
    parser.add_argument("--workers", type=int, default=GPU_COUNT,
                        help="number of parallel environment workers (default: %(default)s)")
    parser.add_argument("--episode-timeout", type=int, metavar="SECONDS",
                        help="override the runner's wall-time limit per episode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manifest-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true",
                      help="exercise the workers with Habitat and a local scripted API")
    parser.add_argument("--record-spl", action="store_true", help="retain SPL in trusted evaluation summaries")
    parser.add_argument("--slots", help="optional comma-separated manifest slots for targeted reruns")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.episode_timeout is not None and args.episode_timeout < 1:
        parser.error("--episode-timeout must be positive")
    root = args.output.resolve()
    dataset = Path(os.environ.get("EMBODIEDSCORE_DATA_ROOT", "data/embodiedscore/datasets"))
    train = dataset / "vlnce/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz"
    with gzip.open(train, "rt") as f:
        rows = select(json.load(f)["episodes"], args.seed)
    slots = list(range(8)) + list(range(80, 88)) if args.dry_run else list(range(100))
    if args.slots:
        slots = sorted({int(i) for i in args.slots.split(",")})
    if not slots or min(slots) < 0 or max(slots) >= 100:
        parser.error("slots must be in 0..99")
    if not (args.manifest_only or args.dry_run):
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

    overrides = [
        "harness=cc", "model=deepseek-flash", "+models.deepseek-flash.cc.id=deepseek-flash",
    ]
    if args.dry_run:
        overrides.append("api=fake")
        os.environ.pop("ANTHROPIC_API_KEY", None)
    app = runner.compose_app("std_r2r_es_bareES", overrides)
    if args.model is not None:
        app["agent"]["model"]["id"] = args.model
    app["task"].update(split="train", require=[str(train.resolve())])
    name = "rsi_train_baseline"
    run_dir = private / (f"fakeapi_{name}" if args.dry_run else "runner")
    app["run"].update(name=name, dir=str(run_dir),
                      episodes=",".join(map(str, slots)), workers=args.workers)
    if args.episode_timeout is not None:
        app["run"]["episode_timeout_s"] = args.episode_timeout
    if args.dry_run:
        app["run"]["worker_stagger_s"] = 0
    app["run"]["retry"]["max_attempts"] = 1
    app["env"].update(_target_="rsi_collect.env.CollectionEnv",
                      manifest=str(manifest), audit=str(private / "anchors"), record_spl=args.record_spl)
    handles = []
    try:
        for i in range(args.workers):
            port = args.port + i
            env = dict(app["env"], gpu_id=i % GPU_COUNT)
            handles.append(envserver.launch(env, port, private / f"server-{i}.log"))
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
            export_one(root, slot, rows[slot], record, run_dir=run_dir)
        except (KeyError, ValueError, OSError) as exc:
            print(f"Slot {slot} incomplete: {exc}")
            failed.append(slot)
    if failed:
        mode = "--dry-run " if args.dry_run else ""
        raise SystemExit(f"Retry into a new output directory with {mode}--slots " + ",".join(map(str, failed)))


if __name__ == "__main__":
    main()

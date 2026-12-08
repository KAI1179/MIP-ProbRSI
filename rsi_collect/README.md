# R2R train baseline collection

From the MIP root in the Linux environment used for bareES, activate the existing DeepSeek Claude Code endpoint (ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN) and expose GPUs 0–7. The dataset loader uses EMBODIEDSCORE_DATA_ROOT or data/embodiedscore/datasets. Its vlnce/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz and matching scene assets must be installed.

Run a wiring check before the first collection. It uses the real Claude Code harness, MIP bridge and Habitat with a local scripted endpoint. The following command starts 16 workers together and runs 16 episodes (eight search and eight development). Dry-run exports belong to the smoke test.

    python -m rsi_collect.run --dry-run --workers 16 --output outputs/rsi-train-smoke

Look for 16 completed episodes and `aggregate.episode_count: 16` in `outputs/rsi-train-smoke/private/fakeapi_rsi_train_baseline/summary.json`. To check that the workers overlap, inspect the start/done messages and GPU activity with `nvidia-smi` during the run. The mock endpoint does not measure DeepSeek limits or latency.

Start collection with a fresh output directory after the dry run completes.

    python -m rsi_collect.run --output outputs/rsi-train-01

If your Anthropic-compatible endpoint uses a model alias, pass its exact ID with `--model`.

To retry provider failures, pass the missing `--slots` and a fresh output directory. Use `--workers` to set the concurrency.
Use `--episode-timeout SECONDS` to override the runner's wall-time limit per episode.

The default run starts eight independent loopback servers, ports 9420–9427, with one server per GPU on IDs 0–7. Use --port to select a different contiguous range. It uses the original CC bareES action budget and observation schedule. Private files retain the runner logs and all attempts, including incomplete episodes. On partial failure the command exits nonzero and prints manifest slots to rerun with --slots in a fresh output directory. Reuse the same seed and identical train file and compare the saved manifest and dataset checksum when combining runs.

The deterministic manifest assigns slots 0–79 to search and 80–99 to held-out development. It balances sampling over disjoint scene sets and suppresses repeated route identifiers and identical reference paths. --manifest-only writes the split without starting servers or calling a model.

Only the trusted collector reads private/ (0700), including its per-slot, per-attempt poses.jsonl. Each snapshot represents reset or one executed primitive, in Habitat coordinates, including body quaternion and camera pitch. Keys for future reset requests are the collection directory, slot and primitive step. This command captures anchors; it does not start an active-probe service.

Only mount exports/search into attribution jobs. The following launcher starts the analysis image with this directory at /episodes, read-only, with no network or host home mounts. It deliberately excludes dev, simulation servers and the collector filesystem. Never run untrusted attribution code under the collector's host account. Built-in CC filesystem/shell tools are disabled by the original adapter.

    bash rsi_collect/analyze.sh outputs/rsi-train-01 YOUR_ANALYSIS_IMAGE

Each export contains the instruction, emitted text and available thinking, tool events, executed primitive actions and episode_metrics.success. The collector saves available cached RGB from reset and each primitive under primitive_rgb/, with the primitive step as the filename. Navigation sees images on its original observe schedule. The export copies available observation frames and pairs SDK image results with bridge frames by observation number. Results without a corresponding file still appear in events.jsonl. Poses and raw runner files stay private.

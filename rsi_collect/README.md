# R2R train baseline collection

From the MIP root in the Linux environment used for bareES, activate the existing DeepSeek Claude Code endpoint (ANTHROPIC_BASE_URL and ANTHROPIC_AUTH_TOKEN) and expose GPUs 0–7. The dataset loader uses EMBODIEDSCORE_DATA_ROOT or data/embodiedscore/datasets. Its vlnce/R2R_VLNCE_v1-3_preprocessed/train/train.json.gz and matching scene assets must be installed.

    python -m rsi_collect.run --output outputs/rsi-train-01

The collector starts 16 independent loopback servers, ports 9420–9435, with GPU IDs 0–7 twice. Use --port to select a different contiguous range. It uses the original CC bareES action budget and observation schedule. Private files retain the runner logs and all attempts, including incomplete episodes. On partial failure the command exits nonzero and prints manifest slots to rerun with --slots in a fresh output directory. Reuse the same seed and identical train file; compare the saved manifest and dataset checksum when combining runs. A new output directory identifies each invocation.

The deterministic manifest assigns slots 0–79 to search and 80–99 to held-out development. It balances sampling over disjoint scene sets and suppresses repeated route identifiers and identical reference paths. --manifest-only writes the split without starting servers or calling a model.

Only the trusted collector reads private/ (0700), including its per-slot, per-attempt poses.jsonl. Each snapshot represents reset or one executed primitive, in Habitat coordinates, including body quaternion and camera pitch. Keys for future reset requests are the collection directory, slot and primitive step. This command captures anchors; it does not start an active-probe service.

Only mount exports/search into attribution jobs. The following launcher starts the analysis image with this directory at /episodes, read-only, with no network or host home mounts. It deliberately excludes dev, simulation servers and the collector filesystem. Never run untrusted attribution code under the collector's host account. Built-in CC filesystem/shell tools are disabled by the original adapter.

    bash rsi_collect/analyze.sh outputs/rsi-train-01 YOUR_ANALYSIS_IMAGE

Each complete export contains the instruction, emitted text and available thinking, tool events, actual primitive actions and episode_metrics.success. The collector saves the cached reset RGB at primitive_rgb/0000.png and one frame for each executed primitive, including STOP. Navigation sees images on its original observe schedule. episode.json records each returned observation's tool_use_id, obs filename and primitive step. Export checks the SDK image digest against the saved tool frame, compares its pixels with the primitive snapshot, and requires all primitive frames. Incomplete or ambiguous mappings fail export. Earlier runs without primitive frames or SDK digests require recollection. Poses and raw runner files stay private.

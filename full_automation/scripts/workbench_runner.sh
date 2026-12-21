#!/usr/bin/env bash
set -euo pipefail

: "${RUN_ID:?}"
: "${BUCKET:?}"
: "${WORK_DIR:=/opt/bnc_profiler}"

mkdir -p "${WORK_DIR}/configs" "${WORK_DIR}/scripts" "${WORK_DIR}/data" "${WORK_DIR}/outputs"

gcloud storage cp "gs://${BUCKET}/configs/${RUN_ID}.json" "${WORK_DIR}/configs/run.json"
gcloud storage cp "gs://${BUCKET}/data/train_split.jsonl" "${WORK_DIR}/data/train_split.jsonl"
gcloud storage cp "gs://${BUCKET}/data/test_data.jsonl" "${WORK_DIR}/data/test_data.jsonl"
gcloud storage cp -r "gs://${BUCKET}/scripts/*" "${WORK_DIR}/scripts/"

python3 - <<'PY'
import json, os
from pathlib import Path
p = Path(os.environ["WORK_DIR"]) / "configs/run.json"
cfg = json.loads(p.read_text())
cfg["data"]["train_file"] = f"{os.environ['WORK_DIR']}/data/train_split.jsonl"
cfg["data"]["eval_file"]  = f"{os.environ['WORK_DIR']}/data/test_data.jsonl"
cfg["output_dir"] = f"{os.environ['WORK_DIR']}/outputs/{cfg['id']}/ckpt"
p.write_text(json.dumps(cfg, indent=2))
PY

python3 "${WORK_DIR}/scripts/run_experiment.py" --config "${WORK_DIR}/configs/run.json"
python3 "${WORK_DIR}/scripts/evaluate_profiling.py" \
  --config "${WORK_DIR}/configs/run.json" \
  --model-dir "${WORK_DIR}/outputs/${RUN_ID}/ckpt/final_model" \
  --output-dir "${WORK_DIR}/outputs/${RUN_ID}/eval"

gcloud storage cp -r "${WORK_DIR}/outputs/${RUN_ID}/eval/*" "gs://${BUCKET}/results/${RUN_ID}/"
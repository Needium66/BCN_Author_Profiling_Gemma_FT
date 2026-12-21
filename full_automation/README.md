# Automated BNC2014 Gemma Author Profiling Pipeline

Config-driven CI/CD, Terraform infrastructure, and PyTorch training/evaluation pipeline for forensic author profiling (25 two-year age cohorts from `16-17` to `64-65`, plus binary gender) on the Spoken British National Corpus 2014 (BNC2014).

## Architecture & Design Principles
- **Zero hardcoded model/strategy/GPU choices:** Candidate runs, model IDs (`google/gemma-2-9b`, `google/gemma-3-4b`, `google/gemma-4-E4B`), finetuning options (`qlora`, `lora`, `fft`), hyperparameters, and compute specs live in `configs/experiments.yaml` and `configs/envs/prod.tfvars`.
- **Keyless GCP auth:** GitHub Actions authenticates to GCP via Workload Identity Federation (WIF); Terraform state uses a GCS backend configured at `init` time.
- **Strict sequential execution:** `run_experiment.py` must exit `0` before `evaluate_profiling.py` starts, ensuring evaluation always matches the newly trained checkpoint.

## Repository Layout
- `.github/workflows/auto-profiling-pipeline.yml` — Change detection, conditional Terraform apply, GCS staging, foreground train-then-eval, summary reporting, and optional VM stop.
- `configs/experiments.yaml` — Single source of truth for defaults, `champion_run_id`, and runnable matrix entries.
- `configs/envs/prod.tfvars` — Non-secret environment inputs for Terraform.
- `infra/terraform/` — Parameterized GCS bucket, IAM/WIF bindings, APIs, outputs, and `google_workbench_instance`.
- `scripts/preprocessing.py` & `scripts/bnc_profiling_utils.py` — XML-to-JSONL parsing and deterministic `108,832` train / `12,093` test splits (`seed=42`).
- `scripts/run_experiment.py` — Config-driven trainer supporting `qlora`, `lora`, and `fft`.
- `scripts/evaluate_profiling.py` — Computes exact age accuracy, `±1` adjacent cohort accuracy, gender accuracy, age/gender Macro-F1, JSON validity, and confusion-matrix CSVs.
- `scripts/workbench_runner.sh` — VM-side orchestrator that syncs artifacts, runs training then evaluation, and uploads results to GCS.

## Prerequisites
1. GCP project with billing enabled, A100 80GB (or target GPU) quota approved in your chosen zone, and WIF configured for this repository.
2. Pre-staged BNC2014 splits (`train_split.jsonl` and `test_data.jsonl`) in your GCS artifacts bucket.
3. Hugging Face token (`HF_TOKEN`) available on the Workbench instance for gated Gemma weights.
4. GitHub repository variables configured: `GCP_ENV_NAME`, `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_ZONE`, `GCP_WIF_PROVIDER`, `GCP_TF_SERVICE_ACCOUNT`, `GCP_RUNNER_SERVICE_ACCOUNT`, `ARTIFACTS_BUCKET`, `WORKBENCH_INSTANCE_NAME`, `TF_STATE_BUCKET`, `TF_STATE_PREFIX`, `TF_VARS_FILE`, and `TERRAFORM_VERSION`.

## Switching Models, Strategies, or Hyperparameters
1. Edit `configs/experiments.yaml` (for example, switch `champion_run_id` or update a run's `model_id`, `strategy`, `learning_rate`, or `compute`).
2. Commit and push to `main`
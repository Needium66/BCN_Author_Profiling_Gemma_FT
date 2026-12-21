resource "google_service_account" "workbench_sa" {
  account_id   = "bnc-workbench-sa"
  display_name = "BNC2014 Vertex AI Workbench Runtime SA"
}

resource "google_project_iam_member" "workbench_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter"
  ])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.workbench_servaccount.email}"
}

resource "google_storage_bucket_iam_member" "artifacts_rw" {
  bucket = google_storage_bucket.profiling_artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.workbench_servaccount.email}"
}
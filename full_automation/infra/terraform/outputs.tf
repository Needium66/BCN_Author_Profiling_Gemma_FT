output "artifacts_bucket_name" {
  description = "GCS bucket holding BNC2014 splits, run configs, scripts, and evaluation results"
  value       = google_storage_bucket.profiling_artifacts.name
}

output "artifacts_bucket_url" {
  description = "gs:// URI for the artifacts bucket"
  value       = google_storage_bucket.profiling_artifacts.url
}

output "workbench_service_account_email" {
  description = "Service account email attached to the Vertex AI Workbench instance"
  value       = google_service_account.workbench_sa.email
}

output "workbench_instance_name" {
  description = "Name of the provisioned Vertex AI Workbench instance (empty if disabled)"
  value       = var.enable_workbench ? google_workbench_instance.profiler[0].name : ""
}

output "workbench_state" {
  description = "Current state of the Vertex AI Workbench instance (empty if disabled)"
  value       = var.enable_workbench ? google_workbench_instance.profiler[0].state : ""
}
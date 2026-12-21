project_id = "YOUR_GCP_PROJECT_ID"
region     = "us-central1"
zone       = "us-central1-a"
prefix     = "bnc-profiler"

apis = [
  "aiplatform.googleapis.com",
  "compute.googleapis.com",
  "iam.googleapis.com",
  "notebooks.googleapis.com",
  "storage.googleapis.com",
]

artifacts_bucket_name = "$bucket_name"
force_bucket_destroy  = false
bucket_versioning     = true

workbench_iam_roles = [
  "roles/aiplatform.user",
  "roles/logging.logWriter",
  "roles/monitoring.metricWriter",
]

workbench_service_account_scopes = [
  "https://www.googleapis.com/auth/cloud-platform",
]

enable_workbench = true

workbench_config = {
  name                   = "bnc-profiler-wb"
  desired_state          = "STOPPED"
  machine_type           = "a2-ultragpu-1g"
  accelerator_type       = "NVIDIA_TESLA_A100"
  accelerator_core_count = 1
  vm_image_project       = "deeplearning-platform-release"
  vm_image_family        = "common-cu124-ubuntu-2204-nvidia-550"
  boot_disk_type         = "PD_BALANCED"
  boot_disk_size_gb      = 200
  data_disk_type         = "PD_BALANCED"
  data_disk_size_gb      = 200
  network_self_link      = "projects/YOUR_GCP_PROJECT_ID/global/networks/default"
  subnetwork_self_link   = "projects/YOUR_GCP_PROJECT_ID/regions/us-central1/subnetworks/default"
  disable_proxy_access   = false
  deletion_protection    = false
}

labels = {
  project     = "bnc-author-profiling"
  environment = "prod"
  managed_by  = "terraform"
}
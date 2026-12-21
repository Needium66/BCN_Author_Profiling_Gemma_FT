resource "google_storage_bucket" "profiling_artifacts" {
  name                        = var.artifacts_bucket_name
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false

  versioning {
    enabled = true
  }

  labels = {
    project = "bnc-author-profiling"
    managed = "terraform"
  }
}
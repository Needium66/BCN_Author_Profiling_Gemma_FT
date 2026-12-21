resource "google_workbench_instance" "$workbench_name" {
  name     = var.instance_name
  location = var.zone
  project  = var.project_id

  desired_state                 = var.desired_state # "ACTIVE" or "STOPPED"
  disable_proxy_access          = false
  enable_managed_euc            = false
  deletion_policy               = "DELETE"

  gce_setup {
    machine_type = var.machine_type # e.g. a2-ultragpu-1g or zone-verified A100 80GB SKU
    service_accounts {
      email = google_service_account.workbench_servaccount.email
      scopes = [
        "https://www.googleapis.com/auth/cloud-platform"
      ]
    }

    accelerator_configs {
      type         = var.accelerator_type # verify exact enum/SKU in target zone
      core_count   = 1
    }

    vm_image {
      project = "deeplearning-platform-release"
      family  = "common-cu124-ubuntu-2204-nvidia-550"
    }

    boot_disk {
      disk_type    = "PD_BALANCED"
      disk_size_gb = 200
    }

    data_disks {
      disk_type    = "PD_BALANCED"
      disk_size_gb = 200
    }

    shielded_instance_config {
      enable_secure_boot = true
      enable_vtpm        = true
    }

    network_interfaces {
      network    = var.network_self_link
      subnetwork = var.subnet_self_link
      nic_type   = "GVNIC"
    }

    metadata = {
      install-gpu-driver = "True"
      gcs-bucket         = google_storage_bucket.profiling_artifacts.name
    }
  }

  labels = {
    workload = "gemma-bnc-profiling"
    managed  = "terraform"
  }
}
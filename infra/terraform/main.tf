terraform {
  required_version = ">= 1.5.0"

  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "~> 0.130"
    }
  }
}

provider "yandex" {
  cloud_id  = var.cloud_id
  folder_id = var.folder_id
  zone      = var.zone
}

resource "yandex_vpc_network" "warehouse" {
  name = "${var.project_name}-network"
}

resource "yandex_vpc_subnet" "warehouse" {
  name           = "${var.project_name}-subnet"
  zone           = var.zone
  network_id     = yandex_vpc_network.warehouse.id
  v4_cidr_blocks = [var.subnet_cidr]
}

resource "yandex_vpc_security_group" "warehouse" {
  name       = "${var.project_name}-security-group"
  network_id = yandex_vpc_network.warehouse.id

  ingress {
    description    = "SSH"
    protocol       = "TCP"
    port           = 22
    v4_cidr_blocks = var.allowed_ssh_cidrs
  }

  ingress {
    description    = "API"
    protocol       = "TCP"
    port           = 8000
    v4_cidr_blocks = var.allowed_api_cidrs
  }

  egress {
    description    = "All outbound traffic"
    protocol       = "ANY"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "yandex_compute_instance" "warehouse_api" {
  name        = "${var.project_name}-api"
  platform_id = "standard-v3"
  zone        = var.zone

  resources {
    cores         = var.vm_cores
    memory        = var.vm_memory_gb
    core_fraction = var.vm_core_fraction
  }

  boot_disk {
    initialize_params {
      image_id = var.vm_image_id
      size     = var.vm_disk_gb
      type     = "network-hdd"
    }
  }

  network_interface {
    subnet_id          = yandex_vpc_subnet.warehouse.id
    nat                = true
    security_group_ids = [yandex_vpc_security_group.warehouse.id]
  }

  metadata = {
    ssh-keys  = "${var.vm_user}:${var.ssh_public_key}"
    user-data = templatefile("${path.module}/../cloud-init/user-data.yml.tftpl", {
      repository_url = var.repository_url
      repository_ref = var.repository_ref
    })
  }
}

variable "cloud_id" {
  description = "Yandex Cloud id."
  type        = string
}

variable "folder_id" {
  description = "Yandex Cloud folder id."
  type        = string
}

variable "zone" {
  description = "Yandex Cloud availability zone."
  type        = string
  default     = "ru-central1-a"
}

variable "project_name" {
  description = "Project name used as a resource prefix."
  type        = string
  default     = "warehouse-stock-ml"
}

variable "subnet_cidr" {
  description = "CIDR block for the project subnet."
  type        = string
  default     = "10.10.0.0/24"
}

variable "allowed_ssh_cidrs" {
  description = "CIDR ranges allowed to connect by SSH."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "allowed_api_cidrs" {
  description = "CIDR ranges allowed to access the API."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "vm_user" {
  description = "Default VM user."
  type        = string
  default     = "ubuntu"
}

variable "ssh_public_key" {
  description = "Public SSH key for VM access."
  type        = string
}

variable "vm_image_id" {
  description = "Base Linux image id."
  type        = string
}

variable "vm_cores" {
  description = "VM CPU cores."
  type        = number
  default     = 2
}

variable "vm_memory_gb" {
  description = "VM memory in GB."
  type        = number
  default     = 4
}

variable "vm_core_fraction" {
  description = "VM core fraction."
  type        = number
  default     = 20
}

variable "vm_disk_gb" {
  description = "VM boot disk size in GB."
  type        = number
  default     = 20
}

variable "repository_url" {
  description = "Git repository URL with project code."
  type        = string
}

variable "repository_ref" {
  description = "Git ref to deploy."
  type        = string
  default     = "main"
}

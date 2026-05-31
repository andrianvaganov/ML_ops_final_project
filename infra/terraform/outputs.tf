output "external_ip" {
  description = "Public IP address of the API VM."
  value       = yandex_compute_instance.warehouse_api.network_interface[0].nat_ip_address
}

output "api_url" {
  description = "API base URL."
  value       = "http://${yandex_compute_instance.warehouse_api.network_interface[0].nat_ip_address}:8000"
}

output "health_url" {
  description = "API health-check URL."
  value       = "http://${yandex_compute_instance.warehouse_api.network_interface[0].nat_ip_address}:8000/health"
}

# Homelab Infrastructure

## Network Architecture
- 3-node Proxmox cluster (AMDPVE, PVE, ZimaBoard)
- Ceph distributed storage: 27TB raw, 8 OSDs
- pfSense firewall: Glovary i3 N355, 6x 2.5GbE
- 9 VLANs for network segmentation

## Key Systems
- AMDPVE: Ryzen 9 7900X, 128GB RAM, 7900XTX GPU
- AI Stack: OpenWebUI, Ollama, Qdrant, vLLM
- Security: Wazuh SIEM, Security Onion
- Domain: lab.arpa (10.0.x.0/24 subnets)

## AI Models
- qwen2.5:14b - Fast chat/summaries
- qwen2.5-coder:7b - Code generation
- deepseek-r1:32b - Deep reasoning
- nomic-embed-text - RAG embeddings

## Purpose
SOC analyst training, ethical hacking, vulnerability assessment, career portfolio development.

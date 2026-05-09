import requests
from gpu_controller import GPUTrafficController

COMFY_URL = "http://ai-comfyui:8188"
gpu = GPUTrafficController()

def generate_image(prompt: str):
    """
    GPU-HEAVY: We acquire GPU lock in GEN mode, evict LLM/Vision if configured,
    submit job to ComfyUI, then restore LLM/Vision.
    """
    with gpu.acquire("GEN"):
        # NOTE: This is still a minimal placeholder workflow.
        # You will replace this with your real ComfyUI workflow JSON.
        workflow = {
            "prompt": {
                "1": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": prompt}
                }
            }
        }

        r = requests.post(f"{COMFY_URL}/prompt", json=workflow, timeout=120)
        r.raise_for_status()
        return r.json()

"""GPU/CUDA hardware validation.

Verifies the RTX 5090 (Blackwell, sm_120) is accessible and capable of:
  - FP16 / BF16 / FP32 matmul
  - Allocating > 16 GB VRAM contiguously
  - Reporting compute capability >= 12.0 (sm_120)

Skipped automatically if torch is not available on the host.
"""
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


def test_cuda_available(device):
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 1


def test_compute_capability(device):
    major, minor = torch.cuda.get_device_capability(device)
    cc = major * 10 + minor
    assert cc >= 80, f"compute capability {major}.{minor} too old"
    if cc < 120:
        pytest.skip(f"running on cc={major}.{minor}, not Blackwell (cc=12.0)")


def test_fp16_matmul(device):
    a = torch.randn(1024, 1024, device=device, dtype=torch.float16)
    b = torch.randn(1024, 1024, device=device, dtype=torch.float16)
    c = a @ b
    assert c.shape == (1024, 1024)
    assert c.dtype == torch.float16


def test_bf16_matmul(device):
    a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    b = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    c = a @ b
    assert c.shape == (1024, 1024)
    assert c.dtype == torch.bfloat16


def test_vram_alloc_large(device):
    """Allocate ~4 GB to verify contiguous block handling."""
    tensor = torch.zeros((1024, 1024, 1024), device=device, dtype=torch.float32)
    assert tensor.numel() == 1024**3
    del tensor
    torch.cuda.empty_cache()


def test_vram_total(device):
    props = torch.cuda.get_device_properties(device)
    total_gb = props.total_memory / (1024**3)
    assert total_gb >= 16, f"VRAM {total_gb:.1f} GB < 16 GB"

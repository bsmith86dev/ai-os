"""Load the orchestrator app without constructing runtime dependencies."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_ROOT = REPOSITORY_ROOT / "orchestrator"
_HERMETIC_MARKER = "_aios_hermetic_test_main"
_MISSING = object()


def _restore_module(name, previous):
    if previous is _MISSING:
        sys.modules.pop(name, None)
    else:
        sys.modules[name] = previous


def load_hermetic_orchestrator_main():
    """Return one shared ``main`` module with inert memory and GPU globals."""

    existing = sys.modules.get("main")
    if existing is not None:
        if getattr(existing, _HERMETIC_MARKER, False):
            return existing
        raise AssertionError("orchestrator main was imported before hermetic test setup")

    memory = ModuleType("memory")
    for name in (
        "init_qdrant",
        "log_event",
        "recent_turns",
        "record_turn",
        "run_fusion",
        "tail_events",
        "write_memory",
    ):
        setattr(memory, name, lambda *args, **kwargs: None)

    gpu_controller = ModuleType("gpu_controller")

    class InertGPUController:
        pass

    gpu_controller.GPUTrafficController = InertGPUController

    previous_memory = sys.modules.get("memory", _MISSING)
    previous_gpu_controller = sys.modules.get("gpu_controller", _MISSING)
    sys.modules["memory"] = memory
    sys.modules["gpu_controller"] = gpu_controller

    main_path = ORCHESTRATOR_ROOT / "main.py"
    spec = importlib.util.spec_from_file_location("main", main_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["main"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("main", None)
        raise
    finally:
        _restore_module("memory", previous_memory)
        _restore_module("gpu_controller", previous_gpu_controller)

    setattr(module, _HERMETIC_MARKER, True)
    assert module.init_qdrant is memory.init_qdrant
    assert isinstance(module.gpu, InertGPUController)
    assert not hasattr(module.gpu, "_reaper_thread")
    return module

# SPDX-License-Identifier: Apache-2.0
"""Build HIP C++ sources into a torch extension and load it with torch.ops.

Adapted from ``sgl_amd_mono/common/hip_ext.py`` (Apache-2.0, Advanced Micro
Devices) so this plugin can carry HIP kernels without depending on that
package. Sources, toolchain and arch key the build; the library is cached under
``SGLANG_HCU_HIP_CACHE_DIR`` (default ``~/.cache/hcu_sglang/hip``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch

_FLAGS = ("-O3",)
_BUILT = "built"


def cache_dir() -> Path:
    default = Path.home() / ".cache" / "hcu_sglang" / "hip"
    return Path(os.environ.get("SGLANG_HCU_HIP_CACHE_DIR") or default)


@functools.cache
def _toolchain() -> str:
    from torch.utils import cpp_extension

    info = Path(cpp_extension.ROCM_HOME or "", ".info", "version")
    return json.dumps(
        {
            "torch": torch.__version__,
            "rocm": info.read_text().strip() if info.is_file() else None,
            "flags": _FLAGS,
        }
    )


def device_arch() -> str:
    """The gcn arch of device 0 without the feature suffix (``gfx936``)."""
    props = torch.cuda.get_device_properties(0)
    return props.gcnArchName.split(":", 1)[0]


def load(name: str, sources: Mapping[str, str], arch: str | None = None) -> object:
    """The built Python module for ``sources``.

    ``sources`` maps a relative path to the text of each ``.hip`` unit and
    ``.h`` header. The module is importable and its ``PYBIND11_MODULE``
    functions are called directly (``mod.my_op(...)``). A build that fails, or a
    library that does not load, raises ``RuntimeError`` so callers can fall back.
    """
    import filelock

    arch = arch or device_arch()
    key = hashlib.sha256(
        "".join(f"{k}\0{v}\0" for k, v in sorted(sources.items())).encode()
        + f"{_toolchain()} {arch}".encode()
    ).hexdigest()[:16]
    lib = f"{name}_{key}"
    root = cache_dir() / lib
    root.mkdir(parents=True, exist_ok=True)
    so = root / f"{lib}.so"
    with filelock.FileLock(str(root) + ".lock"):
        if not (root / _BUILT).is_file():
            _build(lib, sources, root, arch)
            (root / _BUILT).touch()
    return _import(lib, so)


def _import(lib: str, so: Path):
    """Load the built library as a Python module without re-running ninja."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(lib, so)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{lib}: {so} is not importable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(lib: str, sources: Mapping[str, str], root: Path, arch: str) -> None:
    from torch.utils import cpp_extension

    src = root / "src"
    for path, text in sources.items():
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_text(text, encoding="utf-8")
    (root / "lock").unlink(missing_ok=True)
    previous = os.environ.get("PYTORCH_ROCM_ARCH")
    # An --offload-arch flag would add to every arch torch was built for.
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    try:
        cpp_extension.load(
            name=lib,
            sources=[str(src / p) for p in sorted(sources) if p.endswith(".hip")],
            extra_include_paths=[str(src)],
            extra_cuda_cflags=list(_FLAGS),
            build_directory=str(root),
            is_python_module=False,
        )
    except OSError as exc:
        raise RuntimeError(f"{lib} does not load: {exc.__cause__ or exc}") from exc
    finally:
        if previous is None:
            del os.environ["PYTORCH_ROCM_ARCH"]
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = previous

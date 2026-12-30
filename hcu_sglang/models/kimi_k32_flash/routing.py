from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import fcntl
import functools
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import torch


@functools.cache
def _compile(source):
    compiler = os.getenv("HIPCC") or shutil.which("hipcc")
    if not compiler:
        raise RuntimeError("K3.2 routing requires hipcc")
    flags = ("-O3", "-std=c++17", "--offload-arch=gfx936", "-shared", "-fPIC")
    key = hashlib.sha256(source.read_bytes() + repr((
        str(Path(compiler).resolve()), torch.version.hip, flags,
        subprocess.check_output([compiler, "--version"], timeout=30),
    )).encode()).hexdigest()[:24]
    directory = Path.home() / ".cache/hcu_sglang/k32_routing" / key
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "routing.so"
    if not path.is_file():
        with (directory / "build.lock").open("a") as lock:
            deadline = time.monotonic() + 200
            while not path.is_file():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("K3.2 HIP routing build timed out")
                    time.sleep(0.1)
                    continue
                if not path.is_file():
                    with tempfile.TemporaryDirectory(dir=directory) as tmp:
                        output = Path(tmp) / "routing.so"
                        subprocess.run([compiler, *flags, str(source), "-o", str(output)],
                                       check=True, timeout=180)
                        output.replace(path)
                break
    return ctypes.CDLL(str(path))


@functools.cache
def _library():
    lib = _compile(Path(__file__).with_suffix(".cu"))
    lib.select16.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2
    lib.align576.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
    lib.select16.restype = lib.align576.restype = ctypes.c_int
    return lib


_moe_capture = ContextVar("k32_moe_capture", default=False)


@contextmanager
def capture_routing():
    _library()
    token = _moe_capture.set(True)
    try:
        yield
    finally:
        _moe_capture.reset(token)


def _supported(x):
    return (x.is_cuda and x.is_contiguous() and x.ndim == 2 and 1024 <= x.shape[0] <= 32768
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx936"
            and (not torch.cuda.is_current_stream_capturing() or _moe_capture.get()))


def select_random(ranking, scores, k, *, from_logits=False):
    if (k != 16 or not _supported(ranking) or ranking.shape[1] != 576
            or ranking.shape[0] % 4 or ranking.shape != scores.shape
            or ranking.device != scores.device or not scores.is_contiguous()
            or ranking.dtype != torch.float32 or scores.dtype != torch.float32):
        return None
    rows = ranking.shape[0]
    ids = ranking.new_empty((rows, 16), dtype=torch.int32)
    weights = scores.new_empty((rows, 16))
    with torch.cuda.device(ranking.device):
        status = _library().select16(
            torch.cuda.current_stream().cuda_stream, ranking.data_ptr(), scores.data_ptr(),
            ids.data_ptr(), weights.data_ptr(), rows, int(from_logits),
        )
    if status:
        raise RuntimeError(f"K3.2 expert selection failed with HIP status {status}")
    return ids, weights


def wrap_align(original):
    def align(topk_ids, block_size, num_experts, expert_map=None):
        if (num_experts != 576 or expert_map is not None or block_size not in (16, 32, 64, 128)
                or topk_ids.dtype != torch.int32 or not _supported(topk_ids) or topk_ids.size(1) != 16):
            return original(topk_ids, block_size, num_experts, expert_map)
        count = topk_ids.numel()
        capacity = count + 576 * (block_size - 1)
        out = topk_ids.new_empty((capacity,))
        experts = topk_ids.new_zeros(((capacity + block_size - 1) // block_size,))
        padded = topk_ids.new_empty((1,))
        scratch = topk_ids.new_zeros((576,))
        with torch.cuda.device(topk_ids.device):
            status = _library().align576(
                torch.cuda.current_stream().cuda_stream, topk_ids.data_ptr(), scratch.data_ptr(),
                out.data_ptr(), experts.data_ptr(), padded.data_ptr(), count, block_size,
            )
        if status:
            raise RuntimeError(f"K3.2 expert alignment failed with HIP status {status}")
        return out, experts, padded

    return align


@functools.cache
def _moba_library():
    lib = _compile(Path(__file__).with_name("moba_topk.cu"))
    lib.select511.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6
    lib.select511.restype = ctypes.c_int
    return lib


@functools.cache
def _compiler_available():
    return bool(os.getenv("HIPCC") or shutil.which("hipcc"))


def use_moba_topk(q, columns, width, prefix):
    return (16384 <= columns < 65536 and _compiler_available()
            and width >= 64 and prefix >= 2048 and q.is_cuda
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx936"
            and not torch.cuda.is_current_stream_capturing())


def select_history(scores, blocks, start, prefix):
    b, rows, columns = scores.shape
    width = blocks.shape[1]
    if (not scores.is_cuda or scores.device != blocks.device or scores.dtype != torch.float32
            or blocks.dtype != torch.int32 or not scores.is_contiguous() or not blocks.is_contiguous()
            or blocks.shape != (b, width, 512) or start < 0 or start + rows > width
            or not 4096 <= columns < 65536 or prefix < 2048 or (prefix + width - 1) // 4 != columns):
        raise ValueError("Invalid K3.2 MoBA history tile")
    code = _moba_library().select511(
        torch.cuda.current_stream(scores.device).cuda_stream, scores.data_ptr(), blocks.data_ptr(),
        b, width, columns, rows, start, prefix,
    )
    if code:
        raise RuntimeError(f"K3.2 MoBA TopK HIP launch failed ({code})")

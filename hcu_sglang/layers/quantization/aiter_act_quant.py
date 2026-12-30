import ast
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import inspect
import logging
import os
import textwrap
import types


logger = logging.getLogger(__name__)
_SOURCE_HASHES = {
    "aiter_moe": "b4491162eb3828455c743387147e2c2daca9f2015d32281f017d039de0142e92",
    "fused_experts_impl_marlin": "fe37bc89348d300e1146d560c0ea4923b2bea97cc900ea4cc7d10f8ec605cbe8",
    "inplace_fused_experts": "714f065fb9ace416f6fc0a763f3da09ba0831bef4fea5eeb8f62b5955efb95c7",
    "outplace_fused_experts": "901a6be194666bec1bbe596a3772c67172ffac795a9000f9586e89d0e2bcb984",
    "moe_c_fused_experts": "3971a124291b6ffa6373896362707f2b8cae429706f0873408f15e7e8f523484",
}


_AITER_019_HASHES = {
    "aiter_moe": "940dbe0d04129b6b13a3c76a9b3451f16a79d90b2e14752e6171de4a0b7feed3",
    "inplace_fused_experts": "f5f4e7db429783d24c87ad14b084330df697684c73cd3459c844579f0df7b690",
    "outplace_fused_experts": "9631725fc865c0cbab3744f7b4cd9c7955bc1836f38decfaffd3dbda7936107b",
    "moe_c_fused_experts": "a329131ecce42f57dce43b61d50a1e0a371ec83431b15a3a5ca7e64fc5078596",
    "fused_experts_impl_marlin": "ae901429d2d1604a6158953a4c4515fe3a0c132a55ffc6bfe6564ed6e2da26cf",
}


def _syntax(original):
    if not isinstance(original, types.FunctionType) or original.__closure__:
        raise RuntimeError("AITER activation fusion requires verified Python functions")
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)).strip())
    digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    if digest not in (_SOURCE_HASHES[original.__name__], _AITER_019_HASHES[original.__name__]):
        raise RuntimeError("AITER activation fusion source changed; review compatibility or disable fusion")
    return tree


def _clone(original, namespace):
    _syntax(original)
    result = types.FunctionType(original.__code__, namespace, original.__name__,
                                original.__defaults__, original.__closure__)
    result.__kwdefaults__ = original.__kwdefaults__
    return result


def _private_entry(original, namespace):
    if not original.__closure__:
        if original.__name__ != "moe_c_fused_experts":
            raise RuntimeError("AITER activation fusion entry leaf changed")
        return _clone(original, namespace)
    if original.__module__ != "aiter.jit.utils.torch_guard":
        raise RuntimeError("AITER activation fusion entry wrapper changed")
    children = [i for i, cell in enumerate(original.__closure__)
                if isinstance(cell.cell_contents, types.FunctionType)]
    if len(children) != 1:
        raise RuntimeError("AITER activation fusion entry wrapper contract changed")
    return _private_entry(original.__closure__[children[0]].cell_contents, namespace)


_k32_prefill = ContextVar("hcu_k32_prefill", default=False)


@contextmanager
def k32_prefill(enabled):
    token = _k32_prefill.set(enabled)
    try:
        yield
    finally:
        _k32_prefill.reset(token)


def select_aiter_entry(original, *, experts, topk, n, k, ep, activation):
    if (_k32_prefill.get() and (experts, ep) in ((576, 1), (288, 2)) and topk == 16
            and k == 2048 and n in (512, 1024, 2048) and activation == "silu"):
        return build_aiter_act_quant(getattr(original, "_hcu_unfused", original), humming=True)
    return original


def _humming_silu_mul_int8(x, *, dtype):
    import torch
    from humming.jit.hip import launch

    rows, channels = x.shape
    width = channels // 2
    if (dtype != torch.int8 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or channels not in (512, 1024, 2048) or not 0 < rows < 2**31):
        raise ValueError("Invalid K3.2 Flash gate/up layout for Humming")
    codes = torch.empty((rows, width), device=x.device, dtype=dtype)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    launch("silu_quant", "humming_silu_mul_token_i8", "ppppqiiifiiiii", x.device,
           x, codes, scales, None, rows, 1, rows, width, 0.0, 0, 0, 0, 0, 0)
    return codes, scales


class _FuseActivation(ast.NodeTransformer):
    def __init__(self, *, humming=False):
        self.humming = humming
        self.activations = 0
        self.consumers = 0

    def visit_If(self, node):
        if (len(node.body) == 1 and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Call)
                and isinstance(node.body[0].value.func, ast.Name)
                and node.body[0].value.func.id == "moe_c_silu_and_mul"):
            self.activations += 1
            eligible = (
                "tokens_in_chunk > 0 and N in (512, 1024, 2048)" if self.humming
                else "tokens_in_chunk >= 128 and N == 1280 and _hcu_use_triton_quant(intermediate_cache2)"
            )
            replacement = ast.parse(
                "if (use_int8_w4a8 and block_shape is None and curr_a2_scale is None "
                f"and intermediate_cache1.dtype == torch.bfloat16 and {eligible}):\n"
                "    _hcu_q, _hcu_scale = _hcu_fuse(intermediate_cache1.view(-1, N), dtype=torch.int8)\n"
                "else:\n"
                "    pass\n"
            ).body[0]
            replacement.orelse = node.body
            node.body = [replacement]
            return node
        return self.generic_visit(node)

    def visit_For(self, node):
        before = self.activations
        self.generic_visit(node)
        if self.activations > before:
            node.body[:0] = ast.parse("_hcu_q = None\n_hcu_scale = None").body
        return node

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name)
                and node.func.id == "invoke_fused_moe_kernel_marlin"
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "intermediate_cache2"):
            self.consumers += 1
            node.args[0] = ast.parse("_hcu_q if _hcu_q is not None else intermediate_cache2", mode="eval").body
            node.args[3] = ast.parse("_hcu_scale if _hcu_q is not None else curr_a2_scale", mode="eval").body
        return self.generic_visit(node)


class _PrivateImport(ast.NodeTransformer):
    def __init__(self):
        self.count = 0

    def visit_ImportFrom(self, node):
        if (node.module == "fused_moe_c" and node.level == 1
                and len(node.names) == 1 and node.names[0].name == "moe_c_fused_experts"):
            self.count += 1
            return ast.parse("moe_c_fused_experts = _hcu_moe_c_fused_experts").body[0]
        return node


def _compile(original, tree, namespace):
    ast.fix_missing_locations(tree)
    exec(compile(tree, inspect.getfile(original), "exec"), namespace)
    return namespace[original.__name__]


def _use_triton_quant(activation):
    backend = os.environ.get("AITER_PTQ_I8_BACKEND", "auto")
    return backend in ("legacy", "triton") or (
        backend == "auto" and activation.numel() >=
        int(os.environ.get("AITER_PTQ_I8_HIP_MAX_ELEMS", "25000000")))


def lazy_aiter_act_quant(original):
    @functools.wraps(original)
    def result(hidden_states, *args, **kwargs):
        if hidden_states.shape[0] < 128:
            return original(hidden_states, *args, **kwargs)
        return build_aiter_act_quant(original)(hidden_states, *args, **kwargs)

    result._hcu_unfused = original
    return result


def _k32_moe_pair(namespace):
    import torch
    from sglang.srt.runtime_context import get_parallel

    key = "try_get_optimal_moe_config_marlin"
    lookup = namespace.get(key)
    override = namespace.get("get_config")
    p = get_parallel()
    if (not callable(lookup) or not callable(override)
            or (p.tp_size, p.pp_size, p.attn_dp_size, p.moe_ep_size, p.moe_dp_size) != (2, 2, 1, 1, 1)
            or torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] != "gfx936"):
        return

    @functools.lru_cache(maxsize=8)
    def verified_pair(w1, w2, m, flags):
        kws = dict(flags)
        def read(n):
            return tuple(lookup(w1, w2, 16, "int8_w4a8", n, is_bottom=b, **kws)
                         for b in (False, True))

        def tiles(pair):
            return tuple((c.get("MODE"), c.get("BLOCK_SIZE_M")) for c in pair)
        if tiles(read(m)) != ((11203102, 48), (21203102, 48)):
            return None
        pair = read(16384)
        if tiles(pair) != ((11204104, 64), (21204104, 64)):
            return None
        logger.info("K32 prefill MoE configured M=%d BM=64 W13=11204104 W2=21204104", m)
        return pair

    def select(w1, w2, top, dtype, m, *args, **kw):
        if (m in (5120, 5760)
                and not args and top == 16 and dtype == "int8_w4a8"
                and len(w1) == len(w2) == 3 and w1[:2] == (576, 2048) and w2[:2] == (576, 2048)
                and kw.get("use_moe_wna16_cuda") is True and kw.get("block_shape") is None
                and kw.get("is_bottom") in (True, False)
                and all(type(x) in (bool, int, str, type(None)) for x in kw.values()) and not override()):
            flags = tuple(sorted((k, v) for k, v in kw.items() if k != "is_bottom"))
            pair = verified_pair(tuple(w1), tuple(w2), m, flags)
            if pair is not None:
                return dict(pair[int(kw["is_bottom"])])
        return lookup(w1, w2, top, dtype, m, *args, **kw)

    namespace[key] = select


@functools.lru_cache(maxsize=None)
def build_aiter_act_quant(original, *, humming=False):
    from aiter import fused_moe_c
    namespace = dict(vars(fused_moe_c))
    if humming:
        try:
            from humming.jit import hip
        except ModuleNotFoundError as exc:
            if exc.name != "humming":
                raise
            logger.warning("Install humming-das for fused K3.2 prefill. Using AITER activation and quantization.")
            return original
        if not callable(getattr(hip, "launch", None)):
            raise RuntimeError("K3.2 Flash requires humming-das HIP launch support")
        namespace["_hcu_fuse"] = _humming_silu_mul_int8
        from hcu_sglang.models.kimi_k32_flash.serving import fast_prefill

        if fast_prefill():
            from hcu_sglang.models.kimi_k32_flash.routing import wrap_align

            _k32_moe_pair(namespace)
            namespace["moe_align_block_size"] = wrap_align(namespace["moe_align_block_size"])
    else:
        from hcu_sglang.layers.quantization.aiter_act_quant_kernel import silu_mul_int8

        namespace["_hcu_fuse"] = silu_mul_int8
        namespace["_hcu_use_triton_quant"] = _use_triton_quant
    core = fused_moe_c.fused_experts_impl_marlin
    tree = _syntax(core)
    transform = _FuseActivation(humming=humming)
    tree = transform.visit(tree)
    if (transform.activations, transform.consumers) != (1, 1):
        raise RuntimeError("AITER activation fusion producer/consumer contract changed")
    _compile(core, tree, namespace)
    for name in ("inplace_fused_experts", "outplace_fused_experts"):
        namespace[name] = _clone(getattr(fused_moe_c, name), namespace)
    namespace["moe_c_fused_experts"] = _private_entry(fused_moe_c.moe_c_fused_experts, namespace)
    entry_namespace = dict(original.__globals__)
    entry_namespace["_hcu_moe_c_fused_experts"] = namespace["moe_c_fused_experts"]
    tree = _syntax(original)
    transform = _PrivateImport()
    tree = transform.visit(tree)
    if transform.count != 1:
        raise RuntimeError("AITER activation fusion entry contract changed")
    private = _compile(original, tree, entry_namespace)

    @functools.wraps(original)
    def result(hidden_states, *args, **kwargs):
        import torch

        if (not humming and hidden_states.shape[0] < 128) or torch.compiler.is_compiling():
            return original(hidden_states, *args, **kwargs)
        return private(hidden_states, *args, **kwargs)

    if humming:
        logger.info("K3.2 Flash prefill enabled AITER W4A8 with Humming SiLU INT8 fusion")
    else:
        logger.info("W4A8 AITER/moe_c activation INT8 fusion enabled for BF16 width 640 with Triton quantization")
    return result

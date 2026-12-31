import os

from . import MODEL_TYPE, validate_spec


def _is_flash(server):
    config = server.tokenizer_manager.model_config.hf_config
    return getattr(config, "model_type", None) == MODEL_TYPE


def set_effort(request, numeric):
    kwargs = dict(request.chat_template_kwargs or {})
    tier = kwargs.pop("reasoning_effort", None) or request.reasoning_effort
    if numeric is None:
        numeric = kwargs.get("reasoning_effort_value")
    if numeric is not None:
        if type(numeric) is not int:
            raise ValueError("reasoning_effort_value: Input should be a valid integer")
        if numeric < 1:
            raise ValueError("reasoning_effort_value: Input should be greater than or equal to 1")
        if numeric > 100:
            raise ValueError("reasoning_effort_value: Input should be less than or equal to 100")
        kwargs["reasoning_effort_value"] = numeric
    elif tier == "none":
        kwargs["thinking"] = False
    elif tier is not None:
        levels = {"minimal": 20, "low": 20, "medium": 30, "high": 40,
                  "xhigh": 50, "ultra": 100, "max": 100}
        if tier not in levels:
            raise ValueError(f"Unsupported K3.2 reasoning_effort {tier!r}")
        kwargs["reasoning_effort_value"] = levels[tier]
    request.chat_template_kwargs = kwargs
    request.reasoning_effort = None


async def around_chat(original, self, request, raw_request):
    if _is_flash(self):
        payload = await raw_request.json() if raw_request is not None else {}
        try:
            set_effort(request, payload.get("reasoning_effort_value"))
        except ValueError as exc:
            return self.create_error_response(str(exc), param="reasoning_effort_value")
        if self.encoding_adapter is not None:
            self.encoding_adapter.uncounted_prompt_tokens = 0
    return await original(self, request, raw_request)


def benchmark_mode():
    mode = os.getenv("HCU_K32_BENCHMARK", "")
    if mode not in ("", "prefill", "decode"):
        raise ValueError(f"Unknown HCU_K32_BENCHMARK mode {mode!r}")
    return mode


def benchmark_seed(seed, *, split=False):
    from sglang.srt.runtime_context import get_device, get_parallel

    group = int(get_parallel().attn_dp_rank) if split else 0
    return int(seed + 10000 * (2 * (get_device().random_seed or 0) + group))


def fast_prefill():
    return benchmark_mode() == "prefill"


def validate_runtime(parallel, memory, spec, *, disaggregation_mode=None):
    mode = benchmark_mode()
    serving_pp = (
        not mode and parallel.pp_size == parallel.tp_size == 2
        and parallel.moe_ep_size == parallel.attn_dp_size == 1
    )
    if serving_pp and (spec.speculative_algorithm or spec.speculative_draft_model_path):
        if disaggregation_mode != "prefill":
            raise ValueError("K3.2 PP2 with EAGLE3 requires a disaggregated prefill worker")
        validate_spec(spec, pd_prefill=True)
    if any(size != 1 for size in (
        parallel.attn_cp_size, parallel.attn_dcp_size, parallel.moe_dp_size,
    )):
        raise ValueError("K3.2 requires a common token layout for attention and MoE")
    if parallel.attn_dp_size > 1:
        if (parallel.attn_dp_size != 2 or parallel.tp_size not in (4, 8)
                or parallel.pp_size != 1 or not parallel.enable_dp_lm_head):
            raise ValueError("K3.2 DP prefill requires two attention groups and a DP language head")
        if os.getenv("HCU_K32_PIPELINE_KDA") == "1":
            raise ValueError("K3.2 attention DP requires whole KDA reductions")
    if parallel.pp_size > 1 or parallel.moe_ep_size > 1 or parallel.attn_dp_size > 1:
        if os.getenv("SGLANG_W4A8_TPMOE_BACKEND") != "aiter":
            raise ValueError("K3.2 PP, DP and EP require the AITER MoE backend")
        if mode != "prefill" and not serving_pp:
            raise ValueError("K3.2 pipeline serving requires TP2 PP2 EP1")
        if parallel.pp_size > 1 and (parallel.pp_size != 2 or parallel.tp_size not in (2, 4, 8)
                                    or parallel.moe_ep_size != 1):
            raise ValueError("K3.2 pipeline prefill requires PP2 with TP2, TP4 or TP8 and EP1")
        if parallel.moe_ep_size not in (1, 2) or parallel.tp_size not in (2, 4, 8):
            raise ValueError("K3.2 supports up to two expert groups")
    if memory.enable_unified_memory:
        raise ValueError("K3.2 eager MoBA requires a non-unified KV pool")
    if mode == "prefill":
        if spec.speculative_algorithm:
            raise ValueError("Prefill benchmarks must run without speculative decoding")
    elif not serving_pp:
        validate_spec(spec)


def align_vision_rope(tower):
    rope = tower.encoder.rope_2d
    height, width = tower.merge_kernel_size
    rope.max_height = (rope.max_height + height - 1) // height * height
    rope.max_width = (rope.max_width + width - 1) // width * width


def benchmark_prefix(mode, request, headers):
    if not isinstance(request.prompt, list) or not request.prompt or type(request.prompt[0]) is not int:
        raise ValueError("K3.2 benchmarks require a single token-id prompt")
    n = len(request.prompt)
    if mode == "decode":
        if not (request.stream and request.ignore_eos and request.return_token_ids):
            raise ValueError("Decode benchmark requires streaming token IDs and ignore_eos")
        return n - 1
    prefix = int(headers["x-benchmark-prefix-length"])
    concurrency = int(headers["x-benchmark-concurrency"])
    if not 0 <= prefix < n or concurrency <= 0 or request.max_tokens != 1:
        raise ValueError("Invalid K3.2 prefill workload")
    return prefix


def after_completion(result, self, request, raw_request=None):
    mode = benchmark_mode()
    if mode and _is_flash(self) and raw_request is not None:
        adapted, _ = result
        prefix = benchmark_prefix(mode, request, raw_request.headers)
        adapted.extra_key = f"k32-benchmark-{prefix}"
    return result


def around_admit(original, self, req, *args, **kwargs):
    marker = "k32-benchmark-"
    if (self.rem_chunk_tokens is None or self.rem_chunk_tokens <= 0 or req.prefix_len
            or not (req.extra_key or "").startswith(marker)):
        return original(self, req, *args, **kwargs)
    credit = int(req.extra_key[len(marker):])
    if not 0 <= credit < len(req.origin_input_ids):
        raise ValueError("Invalid benchmark prefix")
    if credit and not self.can_run_list and hasattr(self, "prefill_max_requests"):
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if (parallel.tp_size, parallel.pp_size) == (2, 2):
            n = len(req.origin_input_ids)
            cap = min(48, max(1, 8192 // (n - credit)), max(1, 775296 // n))
            self.prefill_max_requests = min(cap, self.prefill_max_requests or cap)
    available = self.rem_chunk_tokens
    admitted = len(self.can_run_list)
    self.rem_chunk_tokens += credit
    try:
        return original(self, req, *args, **kwargs)
    finally:
        if len(self.can_run_list) == admitted:
            self.rem_chunk_tokens = available


def benchmark_span(req, size):
    marker = "k32-benchmark-"
    start = req.prefix_len
    total = len(req.origin_input_ids)
    if (not (req.extra_key or "").startswith(marker) or req.output_ids
            or req.retracted_stain or not 0 <= start < start + size <= total):
        raise ValueError("K3.2 benchmark requires unretracted prompt chunks")
    target = int(req.extra_key[len(marker):])
    if not 0 <= target < total or (start and start < target) or start + size <= target:
        raise ValueError("Invalid benchmark prefix or chunk boundary")
    return max(start, target), target


def after_extend(result, self):
    if not benchmark_mode() or self.model_config.hf_config.model_type != MODEL_TYPE:
        return result
    marker = "k32-benchmark-"
    if not any((r.extra_key or "").startswith(marker) for r in self.reqs):
        return result
    import torch
    from sglang.srt.runtime_context import get_memory

    if not get_memory().disable_radix_cache or self.return_logprob or self.mamba_track_mask is not None:
        raise ValueError("K3.2 benchmarks require private KV without prefix sharing or logprobs")
    spans, prefixes, hits = [], [], []
    start = 0
    for req, size in zip(self.reqs, self.extend_lens):
        prefix, hit = benchmark_span(req, size)
        spans.append(slice(start + prefix - req.prefix_len, start + size))
        prefixes.append(prefix)
        hits.append(hit)
        start += size
    for req, prefix, hit in zip(self.reqs, prefixes, hits):
        req.prefix_len = prefix
        req.cached_tokens = req.cached_tokens_device = hit
    if all(sl.stop - sl.start == size for sl, size in zip(spans, self.extend_lens)):
        return result
    suffixes = [sl.stop - sl.start for sl in spans]
    count = sum(suffixes)
    ids = self.prefill_input_ids_cpu
    compact = torch.empty(count, dtype=ids.dtype, pin_memory=ids.is_pinned())
    torch.cat([ids[sl] for sl in spans], out=compact)
    self.prefill_input_ids_cpu = compact
    self.out_cache_loc = torch.cat([self.out_cache_loc[sl] for sl in spans])
    self.prefix_lens = prefixes
    self.extend_lens = suffixes
    self.extend_num_tokens = count
    self.extend_logprob_start_lens = suffixes.copy()
    return result

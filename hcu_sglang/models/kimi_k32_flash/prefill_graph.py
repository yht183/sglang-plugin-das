import logging
import os

import torch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


def graph_key(batch, input_ids, positions, embeds):
    if (batch.batch_size != 1 or not batch.forward_mode.is_extend_without_speculative()
            or batch.extend_seq_lens_cpu is None or batch.extend_prefix_lens_cpu is None
            or batch.req_pool_indices_cpu is None or batch.mamba_track_mask is not None):
        return None
    width = batch.extend_seq_lens_cpu[0]
    if not 0 < width <= 512 or positions.numel() != width:
        return None
    spec = tuple(None if t is None else (tuple(t.shape), t.dtype, t.device)
                 for t in (input_ids, positions, embeds))
    return (int(width), int(batch.extend_prefix_lens_cpu[0]),
            int(batch.req_pool_indices_cpu[0]), spec)


class ShortPrefillGraph:
    def __init__(self):
        if os.getenv("HCU_K32_NATIVE_FLASHKDA") != "1":
            raise ValueError("Short prefill graphs require native K64V128 FlashKDA")
        self.stream = torch.cuda.Stream()
        self.entries = {}

    def __call__(self, model, ids, positions, batch, embeds):
        key = graph_key(batch, ids, positions, embeds)
        eager = model._forward_layers
        if key is None or (key not in self.entries and len(self.entries) >= 4):
            return eager(ids, positions, batch, embeds)
        meta = get_attn_backend().linear_attn_backend.forward_metadata
        if meta.has_mamba_track_mask or meta.mamba_cache_indices.numel() != 1:
            return eager(ids, positions, batch, embeds)
        main = torch.cuda.current_stream()
        if key not in self.entries:
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                result = eager(ids, positions, batch, embeds)
            main.wait_stream(self.stream)
            self.entries[key] = None
            return result
        fields = [(batch, name) for name in (
            "out_cache_loc", "req_pool_indices", "extend_prefix_lens", "input_ids",
            "positions", "extend_seq_lens", "extend_start_loc", "seq_lens",
        )] + [(meta, "mamba_cache_indices"), (meta, "query_start_loc")]
        inputs = [getattr(obj, name) for obj, name in fields] + [ids, positions, embeds]
        if self.entries[key] is None:
            self.stream.wait_stream(main)
            with get_parallel().tp_group.graph_capture(stream=self.stream):
                buffers = [v.clone() if v is not None else None for v in inputs]
                graph = torch.cuda.CUDAGraph()
                for layer in model.layers:
                    graph.register_generator_state(layer.block_sparse_moe.generator)
                try:
                    for (obj, name), buf in zip(fields, buffers):
                        setattr(obj, name, buf)
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        output = eager(buffers[-3], buffers[-2], batch, buffers[-1])
                    finally:
                        graph.capture_end()
                finally:
                    for (obj, name), value in zip(fields, inputs):
                        setattr(obj, name, value)
            main.wait_stream(self.stream)
            self.entries[key] = graph, buffers, output
            logger.info("K3.2 short prefill graph captured for %d new tokens, prefix %d", *key[:2])
        else:
            graph, buffers, output = self.entries[key]
            for buf, value in zip(buffers, inputs):
                if value is not None:
                    buf.copy_(value)
        graph.replay()
        return output.clone()

from . import VERIFY_WIDTH


def query_slice(total, rank, size):
    if size == 1 or total < max(512, size * size):
        return 0, total, total
    stride = (total + size - 1) // size
    return rank * stride, min((rank + 1) * stride, total), stride


def query_layout(batch, count):
    mode = batch.forward_mode
    size = batch.batch_size
    if mode.is_target_verify() and batch.spec_info.draft_token_num != VERIFY_WIDTH:
        raise ValueError("K3.2 Eagle3 requires four verification rows per request")
    if mode.is_decode():
        widths = [1] * size
    elif mode.is_target_verify() or mode.is_draft_extend_v2():
        widths = [VERIFY_WIDTH] * size
    elif mode.is_extend_without_speculative():
        widths = batch.extend_seq_lens_cpu
        if widths is None:
            widths = batch.extend_seq_lens.tolist()
    else:
        raise ValueError(f"Unsupported K3.2 MoBA forward mode {mode}")
    if len(widths) != size or sum(widths) != count:
        raise ValueError("K3.2 requires unpadded, single-chain query lengths")
    valid = batch.spec_info.num_accept_tokens.tolist() if mode.is_draft_extend_v2() else widths
    if len(valid) != size or any(not 0 < n <= w for n, w in zip(valid, widths)):
        raise ValueError("Invalid Eagle3 accepted lengths")
    return widths, valid


def kda_reduce_parts(rows):
    if rows < 8000:
        return 1
    return 2 if rows < 16384 else 3

"""Shared input-dependent mask semantics; imports Torch only when requested."""
MASKS = ("causal", "window", "text_image", "cross", "video")


def metadata(torch, length, version, device="cpu"):
    """Deterministic irregular boundaries; changing version preserves tensor shapes."""
    pos = torch.arange(length, device=device, dtype=torch.int64)
    cut = max(1, min(length - 1, length // 2 + (version % 3 - 1) * max(1, length // 11)))
    segment = (pos >= cut).long()
    start = torch.where(pos >= cut, cut, 0)
    local = pos - start
    image_start = max(1, length // 13 + (version % 3) * max(1, length // 31))
    image_end = max(image_start + 1, length // 3 - (version % 2) * max(1, length // 17))
    modality = torch.where((local >= image_start) & (local < image_end), segment + 1, -1)
    frame_width = max(1, length // (5 + version % 3))
    return {"segment": segment, "start": start, "modality": modality,
            "frame": local // frame_width,
            "window": torch.tensor(max(1, length // (4 + version % 3)), device=device)}


def mask_callback(strategy, data, scalar_window=None):
    # Capture individual tensors (rather than a changing Python dict) so guards
    # can distinguish data updates from callback/control-flow changes.
    segment, start, modality, frame = (data[k] for k in ("segment", "start", "modality", "frame"))
    window = data["window"] if scalar_window is None else scalar_window
    if strategy == "causal":
        def rule(b, h, q, k):
            return q >= k
    elif strategy == "window":
        def rule(b, h, q, k):
            return (q >= k) & (q - k <= window)
    elif strategy == "text_image":
        def rule(b, h, q, k):
            same_doc = segment[q] == segment[k]
            sparse = same_doc & (q >= k) & ((q - k <= window) | ((k >= start[q]) & (k < start[q] + 4)))
            same_image = (modality[q] > 0) & (modality[q] == modality[k])
            return sparse | same_image
    elif strategy == "cross":
        def rule(b, h, q, k):
            return (q >= k) | ((modality[q] > 0) & (modality[q] == modality[k]))
    elif strategy == "video":
        def rule(b, h, q, k):
            return (segment[q] == segment[k]) & (frame[q] >= frame[k])
    else:
        raise ValueError(strategy)
    return rule


def update_metadata(current, replacement, inplace):
    if not inplace:
        return replacement
    for key in current:
        current[key].copy_(replacement[key])
    return current


def chunked_reference(torch, q, k, v, grad, rule, chunk=128):
    """Independent FP32 math and analytic gradients, bounded Q-row workspace.

    Computes exact softmax-attention derivatives, then sums contiguous GQA
    head groups. No FlexAttention, SDPA, or Mojo helper is used.
    """
    with torch.no_grad():
        q, k, v, grad = [x.detach().float() for x in (q, k, v, grad)]
        batch, hq, length, dim = q.shape
        hkv = k.shape[1]
        group = hq // hkv
        ke, ve = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        out, dq = torch.empty_like(q), torch.empty_like(q)
        dk, dv = torch.zeros_like(ke), torch.zeros_like(ve)
        columns = torch.arange(k.shape[2], device=q.device)[None, :]
        for begin in range(0, length, chunk):
            end = min(begin + chunk, length)
            qs, go = q[:, :, begin:end], grad[:, :, begin:end]
            rows = torch.arange(begin, end, device=q.device)[:, None]
            allowed = rule(0, 0, rows, columns)
            if not allowed.any(-1).all():
                raise ValueError("Reference requires at least one allowed key per row")
            scores = (qs @ ke.transpose(-1, -2)) * dim ** -0.5
            p = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
            out[:, :, begin:end] = p @ ve
            dv += p.transpose(-1, -2) @ go
            dp = go @ ve.transpose(-1, -2)
            ds = p * (dp - (p * dp).sum(-1, keepdim=True)) * dim ** -0.5
            dq[:, :, begin:end] = ds @ ke
            dk += ds.transpose(-1, -2) @ qs
        dk = dk.reshape(batch, hkv, group, k.shape[2], dim).sum(2)
        dv = dv.reshape(batch, hkv, group, v.shape[2], v.shape[3]).sum(2)
        return out, dq, dk, dv

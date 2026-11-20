# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Model and loss helpers for HF models wrapped by FSDPTurbo.

GRPO shares Relax's text policy clipping; SFT mirrors Megatron's masked NLL.
With Ulysses CP, callers feed complete batches while model forwards return
local sequence shards, and SFT statistics are reduced over the CP group.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional

from relax.utils.logging_utils import get_logger
from relax.utils.training.ppo_utils import compute_policy_loss


# FSDPTurbo clip-grads needs this API, which the NPU stack exposes only as
# ``current_device_index``.
if not hasattr(torch.accelerator, "current_device"):
    torch.accelerator.current_device = torch.accelerator.current_device_index  # type: ignore[attr-defined]


logger = get_logger(__name__)


def resolve_auto_model_class(hf_config):
    """Pick the transformers auto class from the checkpoint architecture."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    architecture = (getattr(hf_config, "architectures", None) or [""])[0]
    if any(tag in architecture for tag in ("ForConditionalGeneration", "ForImageTextToText", "ForVision2Seq")):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def load_hf_model(model_path: str, torch_dtype: torch.dtype):
    """Load the HF training model for FSDPTurbo wrapping."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    auto_cls = resolve_auto_model_class(hf_config)
    logger.info(f"Loading training model from {model_path} via {auto_cls.__name__} ({torch_dtype})")
    return auto_cls.from_pretrained(model_path, dtype=torch_dtype, trust_remote_code=True)


def build_microbatches(
    total_lengths: Sequence[int],
    max_tokens_per_gpu: int | None,
    micro_batch_size: int | None = None,
) -> list[list[int]]:
    """Greedy-pack sample indices under padded-token and sample-count budgets.

    Padded positions are ``rows * longest_sample``, not the sum of lengths.
    An over-budget sample still forms a one-sample microbatch.
    """
    if not total_lengths:
        return []
    budgets = [int(t) for t in total_lengths]
    microbatches: list[list[int]] = []
    current: list[int] = []
    current_max_len = 0
    for index, length in enumerate(budgets):
        over_budget = False
        if max_tokens_per_gpu and current:
            padded_positions = (len(current) + 1) * max(current_max_len, length)
            if padded_positions > max_tokens_per_gpu:
                over_budget = True
        if micro_batch_size and len(current) >= micro_batch_size:
            over_budget = True
        if over_budget:
            microbatches.append(current)
            current = []
            current_max_len = 0
        current.append(index)
        current_max_len = max(current_max_len, length)
    if current:
        microbatches.append(current)
    return microbatches


def _pad_batch(
    tokens: Sequence[torch.Tensor],
    device: torch.device,
    pad_id_token: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad tokens with ``pad_id_token``, using zero when it is
    omitted."""
    max_len = max(int(t.numel()) for t in tokens)
    input_ids = torch.full(
        (len(tokens), max_len), 0 if pad_id_token is None else pad_id_token, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(len(tokens), max_len, dtype=torch.long, device=device)
    for row, tensor in enumerate(tokens):
        length = int(tensor.numel())
        input_ids[row, :length] = tensor.to(device=device, dtype=torch.long)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


_NLL_CHUNK_ROWS = 1024  # ~0.95 GiB per FP32 tensor at the Qwen 248k vocabulary.


def _fp32_token_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Recompute FP32 CE intermediates in backward instead of retaining a full
    FP32 vocabulary."""
    from torch.utils.checkpoint import checkpoint

    def compute(chunk_logits: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=chunk_logits.device.type, enabled=False):
            return torch.nn.functional.cross_entropy(
                chunk_logits.float() / temperature, chunk_targets, reduction="none", ignore_index=-100
            )

    if torch.is_grad_enabled() and logits.requires_grad:
        return checkpoint(compute, logits, targets, use_reentrant=False, preserve_rng_state=False)
    return compute(logits, targets)


def _ulysses_cp_context() -> tuple[Any, int, int]:
    """Return ``(group, rank, size)``, or ``(None, 0, 1)`` when CP is
    unavailable.

    The lazy import keeps tests and driver processes free of FSDPTurbo.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    try:
        from fsdp_turbo.distributed.context_parallel.ulysses.utils import get_ulysses_context
    except ImportError:
        return None, 0, 1
    return get_ulysses_context()


def _cp_local_mask(mask: torch.Tensor, group, local_positions: int) -> torch.Tensor:
    """Pad and contiguously shard a full supervised mask like the model's
    sequence."""
    from fsdp_turbo.distributed.context_parallel.batch import (
        pad_tensor_to_group,
        split_tensor_to_group,
    )

    padded_len = local_positions * dist.get_world_size(group)
    if mask.numel() < padded_len:
        mask = torch.nn.functional.pad(mask, (0, padded_len - mask.numel()), value=0.0)
    return split_tensor_to_group(pad_tensor_to_group(mask, group, dim=0, pad_value=0.0), group, dim=0)


def _cp_shard_targets(targets: torch.Tensor, group, local_positions: int) -> torch.Tensor:
    """Right-pad the complete ``[B, T]`` targets to the model's CP grid and
    split.

    ``local_positions`` is the model forward's local shard length. Generic
    recipes shard the bare ``ceil(T / cp)`` grid, but qwen4_exp's consolidated
    forward first pads the fused sequence to a ``cp_size * indexer_compress_ratio``
    multiple, so the target grid must follow the forward's actual local length.
    Padding is -100, which the token CE ignores.
    """
    from fsdp_turbo.distributed.context_parallel.batch import (
        pad_tensor_to_group,
        split_tensor_to_group,
    )

    padded_len = local_positions * dist.get_world_size(group)
    if targets.size(1) < padded_len:
        targets = torch.nn.functional.pad(targets, (0, padded_len - targets.size(1)), value=-100)
    return split_tensor_to_group(pad_tensor_to_group(targets, group, dim=1, pad_value=-100), group, dim=1)


def _cp_expected_local_positions(model: torch.nn.Module, seq_len: int, ulysses_size: int) -> int:
    """Local sequence positions the model forward returns under Ulysses CP.

    Generic recipes shard the bare ``ceil(seq_len / cp)`` positions. The
    qwen4_exp consolidated forward pads the fused sequence to a
    ``cp_size * indexer_compress_ratio`` multiple before sharding (QSA block
    keys pool per shard), so its local shard covers
    ``ceil(seq_len / (cp * ratio)) * ratio`` positions.
    """
    compress_ratio = 1
    for candidate in (model, getattr(model, "model", None)):  # unwrap FSDPTurbo
        config = getattr(candidate, "config", None)
        for text_config in (getattr(config, "text_config", None), config):
            ratio = getattr(text_config, "indexer_compress_ratio", None)
            if ratio:
                compress_ratio = int(ratio)
                break
        if compress_ratio > 1:
            break
    if compress_ratio <= 1:
        return (seq_len + ulysses_size - 1) // ulysses_size
    block = ulysses_size * compress_ratio
    return (seq_len + block - 1) // block * compress_ratio


def _forward_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    temperature: float = 1.0,
    **model_kwargs,
) -> torch.Tensor:
    """Return next-token NLL as fp32 ``[B, T-1]`` using chunked fused CE.

    Chunking avoids retaining full ``[positions, vocab]`` fp32 intermediates.
    With Ulysses CP, shift targets on the complete sequence before applying the
    model's contiguous shard exactly once.
    """
    _ensure_mm_token_type_ids(model, input_ids, model_kwargs)
    # Route labels only to MTP; the main head uses the chunked NLL below.
    labels = model_kwargs.pop("labels", None)
    forward_kwargs = {"use_cache": False, **model_kwargs}
    # MTP-patched models (Qwen3.8/qwen4_exp) consume the final hidden states
    # in their forward hook; without this the MTP loss silently never runs.
    inner = getattr(model, "model", model)
    if getattr(inner, "mtp", None) is not None:
        forward_kwargs["output_hidden_states"] = True
        if labels is not None:
            forward_kwargs["labels"] = labels
            forward_kwargs["mtp_only_labels"] = True
    logits = model(input_ids=input_ids, attention_mask=attention_mask, **forward_kwargs).logits

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    if ulysses_size > 1:
        batch_size = input_ids.size(0)
        # Build global next-token targets before sharding; -100 ignores padding and the last position.
        targets = torch.full(input_ids.shape, -100, dtype=torch.long, device=input_ids.device)
        targets[:, :-1] = input_ids[:, 1:]
        # Mirror the forward's post-fusion shard grid: qwen4_exp pads the fused
        # sequence to a cp_size * indexer_compress_ratio multiple before
        # sharding, so the targets follow the model's local length, not the
        # bare ceil(T / cp) shard of the raw input length.
        expected_local = _cp_expected_local_positions(model, input_ids.size(1), ulysses_size)
        targets = _cp_shard_targets(targets, ulysses_group, expected_local)
        if logits.size(1) != targets.size(1):
            raise ValueError(
                "Ulysses CP shape mismatch: local logits cover "
                f"{logits.size(1)} positions but the target shard has {targets.size(1)} "
                f"(expected {expected_local} for the {input_ids.size(1)}-position fused sequence). "
                "The model forward must shard the fused sequence post-fusion across "
                "the ulysses group (qwen4_exp: built into fsdp_turbo's consolidated "
                "modeling_qwen4_exp forward; other recipes: via module_patches) — "
                "Relax feeds whole samples and never splits batches externally."
            )
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)
        nll = torch.empty(flat_logits.size(0), dtype=torch.float32, device=input_ids.device)
        chunk = _NLL_CHUNK_ROWS
        for start in range(0, flat_logits.size(0), chunk):
            end = min(start + chunk, flat_logits.size(0))
            chunk_nll = _fp32_token_cross_entropy(flat_logits[start:end], flat_targets[start:end], temperature)
            nll[start:end] = chunk_nll.to(torch.float32)
        return nll.reshape(batch_size, -1)

    shifted_logits = logits[:, :-1]  # view [B, T-1, V]
    batch_size, num_positions, vocab_size = shifted_logits.shape
    flat_logits = shifted_logits.reshape(batch_size * num_positions, vocab_size)
    flat_targets = input_ids[:, 1:].reshape(-1)
    nll = torch.empty(batch_size * num_positions, dtype=torch.float32, device=input_ids.device)
    chunk = _NLL_CHUNK_ROWS
    for start in range(0, batch_size * num_positions, chunk):
        end = min(start + chunk, batch_size * num_positions)
        chunk_nll = _fp32_token_cross_entropy(flat_logits[start:end], flat_targets[start:end], temperature)
        nll[start:end] = chunk_nll.to(torch.float32)
    return nll.reshape(batch_size, num_positions)


def _take_mtp_loss(model: torch.nn.Module) -> torch.Tensor | None:
    """Consume the MTP loss stashed on the module by the patched forward.

    FSDP2 rebuilds the output dataclass and drops dynamic attributes. Return
    None when no loss was produced, including ``no_grad`` evaluation.
    """
    inner = getattr(model, "model", model)
    mtp_loss = getattr(inner, "_last_mtp_loss", None)
    if mtp_loss is None:
        return None
    inner._last_mtp_loss = None  # consume for the next microbatch
    if isinstance(mtp_loss, list):
        mtp_loss = [loss for loss in mtp_loss if loss is not None]
        if not mtp_loss:
            return None
        mtp_loss = torch.mean(torch.stack(mtp_loss))
    return mtp_loss


def _forward_token_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    **model_kwargs,
) -> torch.Tensor:
    """Per-position log-probs of the NEXT token: ``[B, T-1]`` (fp32)."""
    return -_forward_token_nll(model, input_ids, attention_mask, **model_kwargs)


def _ensure_mm_token_type_ids(model: torch.nn.Module, input_ids: torch.Tensor, mm_kwargs: dict) -> None:
    """Rebuild Qwen3.5 M-RoPE modality ids when processors omit them.

    Placeholder tokens map to 0=text, 1=image and 2=video, matching
    ``input_ids`` shape. Existing values are discarded to avoid stale
    collation.
    """
    if "image_grid_thw" not in mm_kwargs and "video_grid_thw" not in mm_kwargs:
        return
    # Rebuild this per-token field instead of collating it with per-image fields.
    mm_kwargs.pop("mm_token_type_ids", None)
    image_token_id = None
    video_token_id = None
    for candidate in (model, getattr(model, "model", None)):  # unwrap FSDPTurbo
        config = getattr(candidate, "config", None)
        if config is None:
            continue
        image_token_id = getattr(config, "image_token_id", image_token_id)
        video_token_id = getattr(config, "video_token_id", video_token_id)
    if image_token_id is None and video_token_id is None:
        return  # not a Qwen-style VL config; assume the model needs no marker
    token_type_ids = torch.zeros_like(input_ids)
    if image_token_id is not None:
        token_type_ids[input_ids == int(image_token_id)] = 1
    if video_token_id is not None:
        token_type_ids[input_ids == int(video_token_id)] = 2
    mm_kwargs["mm_token_type_ids"] = token_type_ids


def _collate_multimodal_inputs(
    multimodal_train_inputs: Sequence[Mapping[str, Any] | None] | None,
    microbatch: Sequence[int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Concatenate multimodal tensors along dim 0 in sample order.

    Qwen-VL grid metadata describes image boundaries, so no padding is needed.
    """
    if multimodal_train_inputs is None:
        return {}
    per_key: dict[str, list[torch.Tensor]] = {}
    for sample_index in microbatch:
        mm = multimodal_train_inputs[sample_index]
        if mm is None:
            continue
        for key, value in mm.items():
            if key == "mm_token_type_ids":
                continue  # per-token field: rebuilt in _ensure_mm_token_type_ids
            tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            per_key.setdefault(key, []).append(tensor)
    return {key: torch.cat(tensors, dim=0).to(device) for key, tensors in per_key.items()}


def _slice_response_log_probs(
    token_log_probs: torch.Tensor,
    row: int,
    total_length: int,
    response_length: int,
) -> torch.Tensor:
    """Response-token log-probs for one sample (predicted at positions t-1)."""
    start = total_length - response_length
    return token_log_probs[row, start - 1 : total_length - 1]


@torch.no_grad()
def compute_rollout_log_probs(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatches: Sequence[Sequence[int]],
    device: torch.device,
    temperature: float = 1.0,
) -> list[torch.Tensor]:
    """Recompute response log-probs when rollout log-probs are not reused."""
    model.eval()
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    log_probs: list[torch.Tensor | None] = [None] * len(tokens)
    # Retained eval graphs can exhaust HBM and hang the NPU at the next HCCL collective.
    with torch.no_grad():
        for microbatch in microbatches:
            input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device)
            token_log_probs = _forward_token_log_probs(model, input_ids, attention_mask, temperature=temperature)
            for row, sample_index in enumerate(microbatch):
                log_probs[sample_index] = _slice_response_log_probs(
                    token_log_probs,
                    row,
                    int(total_lengths[sample_index]),
                    int(response_lengths[sample_index]),
                ).clone()
    model.train()
    return [lp for lp in log_probs if lp is not None]


def grpo_microbatch_loss(
    model: torch.nn.Module,
    args,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    *,
    step_sample_count: float | None = None,
    step_token_count: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute GRPO clipped-surrogate loss for one microbatch.

    Accumulate per-sample masked token means over the complete step. The actor
    supplies data-group-averaged sample/token counts for unequal ranks; absent
    overrides, use the complete local batch rather than this microbatch.
    """
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    loss_masks = rollout_data["loss_masks"]
    advantages = rollout_data["advantages"]
    old_log_probs = rollout_data["rollout_log_probs" if args.use_rollout_logprobs else "log_probs"]

    input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device)
    token_log_probs = _forward_token_log_probs(
        model, input_ids, attention_mask, temperature=float(getattr(args, "rollout_temperature", 1.0))
    )

    ratio_clipped_frac = 0.0
    pg_losses: list[torch.Tensor] = []
    sampled_nlls: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        response_length = int(response_lengths[sample_index])
        new_logp = _slice_response_log_probs(token_log_probs, row, total_length, response_length)
        old_logp = old_log_probs[sample_index].to(device=new_logp.device, dtype=new_logp.dtype)
        adv = advantages[sample_index].to(device=new_logp.device, dtype=torch.float32)
        mask = loss_masks[sample_index].to(device=new_logp.device, dtype=torch.float32)

        clip_eps = float(getattr(args, "eps_clip", 0.2))
        high = getattr(args, "eps_clip_high", None)
        high = clip_eps if high is None else float(high)
        # The shared helper is torch.compile-decorated for CUDA. Its eager
        # function keeps the same math without invoking CUDA Inductor on NPU.
        loss_fn = compute_policy_loss
        if new_logp.device.type in ("npu", "privateuseone"):
            loss_fn = getattr(loss_fn, "_torchdynamo_orig_callable", loss_fn)
        loss_per_token, clipped = loss_fn(
            old_logp - new_logp,
            adv.detach(),
            clip_eps,
            high,
            getattr(args, "eps_clip_c", None),
        )
        with torch.no_grad():
            ratio_clipped_frac += ((clipped * mask).sum() / mask.sum().clamp(min=1.0)).item() / len(microbatch)
            sampled_nlls.append((-new_logp * mask).sum() / mask.sum().clamp(min=1.0))

        pg_losses.append((loss_per_token * mask).sum() / mask.sum().clamp(min=1.0))

    from relax.algorithms import get_algorithm

    is_token_global = get_algorithm(args.advantage_estimator).advantage_normalization == "token_global"
    if is_token_global or getattr(args, "calculate_per_token_loss", False):
        # Weight sample means by supervised tokens so microbatch gradients sum to the global token mean.
        local_total = step_token_count
        if local_total is None:
            local_total = sum(float(torch.as_tensor(mask).sum()) for mask in loss_masks)
        local_total = float(local_total) if local_total > 0 else 1.0
        weighted = torch.stack(
            [
                pg_loss * float(loss_masks[sample_index].to(torch.float32).sum())
                for pg_loss, sample_index in zip(pg_losses, microbatch)
            ]
        ).sum()
        loss = weighted / local_total
    else:
        sample_count = step_sample_count if step_sample_count is not None else len(tokens)
        loss = torch.stack(pg_losses).sum() / max(float(sample_count), 1.0)

    metrics = {
        "pg_loss": float(loss.detach().item()),
        "ratio_clipped_frac": ratio_clipped_frac,
        "sampled_nll": float(torch.stack(sampled_nlls).mean().item()),
    }
    return loss, metrics


def _supervised_mask(loss_mask: torch.Tensor, total_length: int, device: torch.device) -> torch.Tensor:
    """Return the next-token supervised mask for positions ``[0, T-1)``.

    Shift left once so position ``i`` supervises token ``i + 1``.
    """
    from relax.utils.sft_utils import align_loss_mask_for_sft

    aligned = align_loss_mask_for_sft(loss_mask.to(dtype=torch.float32))
    return aligned[: total_length - 1].to(device=device)


def sft_step_supervised_tokens(rollout_data: Mapping[str, Any]) -> int:
    """Count supervised next-token positions over all samples in the step.

    Complete, unsharded data masks make this a local computation. The caller
    averages these counts over the actual data group for the per-token
    normalizer. The group's size already excludes CP replicas.
    """
    from relax.utils.sft_utils import align_loss_mask_for_sft

    total = 0
    for total_length, mask in zip(rollout_data["total_lengths"], rollout_data["loss_masks"]):
        aligned = align_loss_mask_for_sft(mask.to(dtype=torch.float32))
        total += int(aligned[: int(total_length) - 1].sum().item())
    return total


def sft_microbatch_loss(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    num_local_samples: int,
    mtp_loss_scaling: float | None = None,
    per_token_loss: bool = False,
    step_token_count: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked next-token NLL for one SFT microbatch.

    By default, average per-sample token means and scale by
    ``len(microbatch) / num_local_samples`` for local-batch accumulation.
    With ``per_token_loss``, divide the raw token sum by ``step_token_count``:
    the whole-step count averaged over the actual data group. Together with
    CP's backward compensation, this offsets FSDP's gradient averaging and
    matches Megatron's global token mean. The caller must skip zero-token steps.

    Ulysses CP reduces NLL sums with forward SUM/backward x CP-size to offset
    FSDP averaging, and reduces grad-free token counts with a plain SUM.
    Positive ``mtp_loss_scaling`` adds the CP-aware MTP loss stashed by the
    patched forward.
    """
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    mm_kwargs = _collate_multimodal_inputs(rollout_data.get("multimodal_train_inputs"), microbatch, device)

    eos_token_id = None
    for candidate in (model, getattr(model, "model", None)):  # unwrap FSDPTurbo
        config = getattr(candidate, "config", None)
        for token_config in (getattr(config, "text_config", None), config):
            eos_token_id = getattr(token_config, "eos_token_id", None)
            if isinstance(eos_token_id, (list, tuple)):
                eos_token_id = eos_token_id[0] if eos_token_id else None
            if eos_token_id is not None:
                break
        if eos_token_id is not None:
            break
    input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device, pad_id_token=eos_token_id)
    mtp_labels = None
    if mtp_loss_scaling:
        # MTP shifts these HF labels itself; -100 ignores padding and unsupervised tokens.
        mtp_labels = torch.full_like(input_ids, -100)
        for row, sample_index in enumerate(microbatch):
            total_length = int(total_lengths[sample_index])
            supervised = rollout_data["loss_masks"][sample_index].to(device=device, dtype=torch.bool)
            mtp_labels[row, :total_length] = input_ids[row, :total_length].masked_fill(
                ~supervised[:total_length], -100
            )
    token_nll = _forward_token_nll(model, input_ids, attention_mask, labels=mtp_labels, **mm_kwargs)

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    nll_sums: list[torch.Tensor] = []
    token_counts: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        mask = _supervised_mask(rollout_data["loss_masks"][sample_index], total_length, device)
        if ulysses_size > 1:
            # token_nll is [B, L] (the local CP shard); align the complete
            # per-sample mask to the same shard.
            nll_row = token_nll[row]
            mask = _cp_local_mask(mask, ulysses_group, token_nll.size(1))
        else:
            nll_row = token_nll[row, : total_length - 1]
        nll_sums.append((nll_row * mask).sum())
        token_counts.append(mask.sum())
    nll_sums = torch.stack(nll_sums)
    token_counts = torch.stack(token_counts)
    if ulysses_size > 1:
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        nll_sums = cp_all_reduce_forward_backward(nll_sums, ulysses_group)
        token_counts = token_counts.detach()
        dist.all_reduce(token_counts, op=dist.ReduceOp.SUM, group=ulysses_group)

    if per_token_loss:
        # Normalize the raw token sum by the grad-free whole-step constant.
        if step_token_count is None or float(step_token_count) <= 0:
            raise ValueError(
                "per-token SFT loss requires a positive step_token_count; "
                "zero supervised-token steps must be skipped by the caller"
            )
        nll_sum = nll_sums.sum()
        mb_token_count = token_counts.sum()
        loss = nll_sum / float(step_token_count)
        metrics = {
            # Per-mb token-mean for display; the caller rebuilds the exact
            # step token-mean from the raw nll_sum / token_count metrics.
            "loss": float((nll_sum / mb_token_count.clamp(min=1.0)).detach().item()),
            "nll_sum": float(nll_sum.detach().item()),
            "token_count": float(mb_token_count.item()),
        }
    else:
        sample_losses = nll_sums / token_counts.clamp(min=1.0)
        mean_loss = sample_losses.mean()
        loss = mean_loss * (len(microbatch) / num_local_samples)
        metrics = {"loss": float(mean_loss.detach().item())}

    mtp_loss = _take_mtp_loss(model) if mtp_loss_scaling else None
    if mtp_loss is not None:
        if per_token_loss:
            # The patched forward returns an MTP mean; weight each microbatch
            # by its token share in per-token mode.
            micro_share = float(mb_token_count.item()) / float(step_token_count)
        else:
            micro_share = len(microbatch) / num_local_samples
        loss = loss + mtp_loss_scaling * mtp_loss * micro_share
        metrics["mtp_loss"] = float(mtp_loss.detach().item())
        metric_weight = float(mb_token_count.item()) if per_token_loss else float(len(microbatch))
        metrics["mtp_numerator"] = metrics["mtp_loss"] * metric_weight
        metrics["mtp_denominator"] = metric_weight
    return loss, metrics


@torch.no_grad()
def sft_microbatch_nll_stats(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
) -> tuple[float, int]:
    """Return ``(sum_neg_log_prob, num_supervised_tokens)`` for evaluation.

    PPL is ``exp(sum / count)`` after the DP-wide sum. Ulysses CP statistics
    are already CP-reduced; the actor's later deduplication counts tokens once.
    """
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    mm_kwargs = _collate_multimodal_inputs(rollout_data.get("multimodal_train_inputs"), microbatch, device)

    input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device)
    token_nll = _forward_token_nll(model, input_ids, attention_mask, **mm_kwargs)

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    nll_sums: list[torch.Tensor] = []
    token_counts: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        mask = _supervised_mask(rollout_data["loss_masks"][sample_index], total_length, device)
        if ulysses_size > 1:
            nll_row = token_nll[row]
            mask = _cp_local_mask(mask, ulysses_group, token_nll.size(1))
        else:
            nll_row = token_nll[row, : total_length - 1]
        nll_sums.append((nll_row * mask).sum())
        token_counts.append(mask.sum())
    stats = torch.stack([torch.stack(nll_sums).sum(), torch.stack(token_counts).sum()])
    if ulysses_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=ulysses_group)
    return float(stats[0].item()), int(stats[1].item())


def _budget_from_config(model_config):
    """Structural budget: the model config declares num_hidden_layers /
    n_routed_experts (+ hash_moe count derived from mlp_layer_types, legacy
    num_hash_layers).

    Values are informational here; _check_budget cross-validates them against
    the target state dict.
    """
    out = {"N_LAYERS": None, "N_EXPERTS": None, "n_hash": 0}
    if model_config is None:
        return out

    def _attr(name, default=None):
        try:
            v = getattr(model_config, name)
            return v if v is not None else default
        except (AttributeError, TypeError):
            return default

    nl = _attr("num_hidden_layers")
    if nl is None:
        mlt = _attr("mlp_layer_types") or _attr("layer_types")
        nl = len(mlt) if mlt else None
    out["N_LAYERS"] = int(nl) if nl is not None else None
    ne = _attr("n_routed_experts")
    out["N_EXPERTS"] = int(ne) if ne is not None else None
    mlt = _attr("mlp_layer_types")
    if isinstance(mlt, (list, tuple)):
        out["n_hash"] = sum(1 for x in mlt if str(x) in ("hash_moe", "hash"))
    else:
        out["n_hash"] = int(_attr("num_hash_layers", 0) or 0)
    return out


def _check_budget(model_config, derived_layers, derived_experts, strict=False):
    """Cross-check model_config-declared layer/expert budget against values
    derived from the target state dict (ground truth).

    The derived values win on mismatch (a wrong config must never silently
    drive the crop). Returns True when consistent.
    """
    if model_config is None:
        return True

    def _attr(name, default=None):
        try:
            v = getattr(model_config, name)
            return int(v) if v is not None else default
        except (AttributeError, TypeError, ValueError):
            return default

    cfg_layers, cfg_experts = _attr("num_hidden_layers"), _attr("n_routed_experts")
    if cfg_layers is None or cfg_experts is None:
        logger.warning("budget cross-check skipped: model_config lacks num_hidden_layers / n_routed_experts")
        return True
    ok = cfg_layers == derived_layers and cfg_experts == derived_experts
    if ok:
        logger.info(
            f"budget config(layers={cfg_layers} experts={cfg_experts}) == "
            f"derived(layers={derived_layers} experts={derived_experts}) OK"
        )
        return True
    msg = (
        f"budget MISMATCH: config declares layers={cfg_layers} experts={cfg_experts} "
        f"but state dict derives layers={derived_layers} experts={derived_experts}; "
        f"using derived values"
    )
    if strict:
        raise ValueError(msg)
    logger.warning(msg)
    return False


def _pad_load_state(model, src_path, device="cpu", model_config=None, strict=False):
    """Load the 4-layer/16-expert novamlx slice into the adapter in memory.

    Translate keys, pack experts, crop compatible tensors and return load
    stats.
    """
    import glob as _glob
    import os as _os
    import re

    import torch
    from examples.deepseekv4 import load_weights as lw
    from safetensors import safe_open

    def dt(single):
        # top-level keys (head.weight -> lm_head.weight); always add one
        # `model.` layer so lm_head.weight hits model.lm_head.weight.
        return "model." + single

    state = model.state_dict()
    T = set(state.keys())
    stats = {"loaded": 0, "missing_final": [], "skipped_extra": [], "packed": 0, "skipped_shape_mismatch": []}

    # derive the per-config layer/expert budget from the target model state dict
    # Adapters expose the double-prefix layout (model.model.layers.N.*);
    # bare backbones the single-prefix one, so both are accepted.
    _layer_re = re.compile(r"model\.(?:model\.)?layers\.(\d+)\..+")
    _n_layers = [int(m.group(1)) for k in T for m in [_layer_re.fullmatch(k)] if m]
    assert _n_layers, "no model.layers.* keys in target state dict"
    N_LAYERS = 1 + max(_n_layers)
    _gu = [k for k in T if re.fullmatch(r"model\.(?:model\.)?layers\.0\.mlp\.experts\.gate_up_proj", k)]
    assert _gu, "model.layers.0.mlp.experts.gate_up_proj missing"
    N_EXPERTS = int(state[_gu[0]].shape[0])
    _cfg_budget = _budget_from_config(model_config)
    logger.info(
        f"budget from config: layers={_cfg_budget['N_LAYERS']} "
        f"experts={_cfg_budget['N_EXPERTS']} hash_moe={_cfg_budget['n_hash']}"
    )
    _check_budget(model_config, N_LAYERS, N_EXPERTS, strict=strict)

    shards = sorted(_glob.glob(_os.path.join(src_path, "*.safetensors")))
    direct, gate_crop, shared_crop, expert_pack = {}, {}, {}, {}
    for rk in sorted({k for sh in shards for k in __ks(sh)}):
        if rk.startswith("mtp."):
            continue
        m = lw._EXPERT_RE.match(rk)
        if m:
            layer, exp, which = int(m.group(1)), int(m.group(2)), m.group(3)
            if layer >= N_LAYERS or exp >= N_EXPERTS:
                stats["skipped_extra"].append(f"exp {layer}/{exp}")
                continue
            expert_pack.setdefault((layer, exp), {})[which] = rk
            continue
        m = lw._GATE_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                stats["skipped_extra"].append(rk)
                continue
            which = m.group(2)
            tgt = dt(
                f"model.layers.{layer}.mlp.gate." + ("weight" if which == "weight" else "e_score_correction_bias")
            )
            if tgt not in T:
                stats["skipped_extra"].append(rk)
                continue
            gate_crop[rk] = tgt
            continue
        m = lw._SHARED_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                stats["skipped_extra"].append(rk)
                continue
            proj = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[m.group(2)]
            tgt = dt(f"model.layers.{layer}.mlp.shared_experts.{proj}.weight")
            if tgt not in T:
                stats["skipped_extra"].append(rk)
                continue
            shared_crop[rk] = tgt
            continue
        tgt = lw._translate_key(rk)
        if tgt is None:
            stats["skipped_extra"].append(rk)
            continue
        layer = int(rk.split(".")[1]) if rk.startswith("layers.") else -1
        if layer >= N_LAYERS:
            stats["skipped_extra"].append(rk)
            continue
        if ".attn.indexer." in rk and ".self_attn.indexer." in tgt:
            suffix = tgt.split(".self_attn.indexer.", 1)[1]
            tgt = f"model.layers.{layer}.self_attn.compressor.indexer.{suffix}"
        tgt = dt(tgt)
        if tgt not in T:
            stats["skipped_extra"].append(rk)
            continue
        direct[rk] = tgt

    for sh in shards:
        with safe_open(sh, framework="pt", device="cpu") as sf:
            for rk in sf.keys():
                tgt = direct.get(rk) or gate_crop.get(rk) or shared_crop.get(rk)
                if tgt is None:
                    continue
                tensor = sf.get_tensor(rk)
                tt = state[tgt]
                if tuple(tensor.shape) == tuple(tt.shape):
                    state[tgt] = tensor.to(device=device, dtype=tt.dtype)
                    stats["loaded"] += 1
                elif tensor.dim() == tt.dim() and all(a >= b for a, b in zip(tensor.shape, tt.shape)):
                    sl = tuple(slice(0, b) for b in tt.shape)
                    state[tgt] = tensor[sl].to(device=device, dtype=tt.dtype)
                    stats["loaded"] += 1
                else:
                    stats["skipped_shape_mismatch"].append((rk, tuple(tensor.shape), tuple(tt.shape)))

    # expert packing
    if expert_pack:
        need = {}
        for (_l, _e), wm in expert_pack.items():
            for w, k in wm.items():
                need[k] = w
        tensors = {}
        for sh in shards:
            with safe_open(sh, framework="pt", device="cpu") as sf:
                for rk in sf.keys():
                    if rk in need:
                        tensors[rk] = sf.get_tensor(rk)
        n_packed = 0
        for (layer, exp), wm in expert_pack.items():
            gu_key_l = dt(f"model.layers.{layer}.mlp.experts.gate_up_proj")
            dp_key_l = dt(f"model.layers.{layer}.mlp.experts.down_proj")
            if "w1" in wm and "w3" in wm and wm["w1"] in tensors and wm["w3"] in tensors:
                gu = torch.cat([tensors[wm["w1"]], tensors[wm["w3"]]], dim=0).to(dtype=state[gu_key_l].dtype)
                state[gu_key_l][exp] = gu
                n_packed += 1
            if "w2" in wm and wm["w2"] in tensors:
                state[dp_key_l][exp] = tensors[wm["w2"]].to(dtype=state[dp_key_l].dtype)
                n_packed += 1
        stats["packed"] = n_packed
        stats["loaded"] += n_packed

    stats["missing_final"] = sorted(T - set(state.keys()))
    return state, stats


def load_deepseek_v4_weights_sharded(model, src_path, model_config=None, strict=False):
    """Fill the local shards of a wrapped + materialized meta DeepSeek-V4 model
    from the native full-checkpoint safetensors, without any whole-model host
    build (the FSDPTurbo train actor calls this instead of the legacy full-CPU-
    build + _pad_load_state path).

    - non-expert params/buffers (attn / norms / compressors / embed / head /
      shared experts / router): read fully once per key (only a few GiB) and
      re-distribute onto each param's own (mesh, placements) via
      distribute_tensor, then copy into the local shard.
    - per-expert MoE weights (mlp.experts.*): native checkpoint stores one
      tensor per expert (layers.N.ffn.experts.K.w1/w2/w3), so only the local
      expert block (EP Shard(0): offset..offset+local_rows) is read and packed
      (gate||up) per expert; rank memory stays O(local shard).
    """
    import glob as _glob
    import os as _os
    import re as _re

    import torch
    from examples.deepseekv4 import load_weights as lw
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor

    state = model.state_dict()  # DTensor-valued local state dict
    T = set(state.keys())

    def _shape(k):
        v = state[k]
        return tuple(v.shape)  # DTensor.shape is the GLOBAL shape

    shp = {k: _shape(k) for k in T}
    _layers = [int(m.group(1)) for k in T for m in [_re.fullmatch(r"model\.(?:model\.)?layers\.(\d+)\..+", k)] if m]
    assert _layers, "no model.layers.* keys in target state dict"
    N_LAYERS = 1 + max(_layers)
    _gu = [k for k in T if _re.fullmatch(r"model\.(?:model\.)?layers\.0\.mlp\.experts\.gate_up_proj", k)]
    assert _gu, "model.layers.0.mlp.experts.gate_up_proj missing"
    N_EXPERTS = int(shp[_gu[0]][0])
    _cfg_budget = _budget_from_config(model_config)
    logger.info(
        f"budget from config: layers={_cfg_budget['N_LAYERS']} "
        f"experts={_cfg_budget['N_EXPERTS']} hash_moe={_cfg_budget['n_hash']}"
    )
    _check_budget(model_config, N_LAYERS, N_EXPERTS, strict=strict)

    def dt(single):
        return "model." + single

    shards = sorted(_glob.glob(_os.path.join(src_path, "*.safetensors")))
    rk_file = {k: sh for sh in shards for k in __ks(sh)}

    small_src = {}  # native rk -> adapter tgt (read fully, small payload)
    exp_src = {}  # (layer, exp, "w1"|"w2"|"w3") -> native rk
    skipped_extra, mismatches = [], []
    for rk in sorted(rk_file):
        if rk.startswith("mtp."):
            continue
        m = lw._EXPERT_RE.match(rk)
        if m:
            layer, exp, which = int(m.group(1)), int(m.group(2)), m.group(3)
            if layer >= N_LAYERS or exp >= N_EXPERTS:
                skipped_extra.append(rk)
                continue
            exp_src[(layer, exp, which)] = rk
            continue
        m = lw._GATE_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                skipped_extra.append(rk)
                continue
            tgt = dt(
                f"model.layers.{layer}.mlp.gate." + ("weight" if m.group(2) == "weight" else "e_score_correction_bias")
            )
            if tgt in T:
                small_src[rk] = tgt
            else:
                skipped_extra.append(rk)
            continue
        m = lw._SHARED_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                skipped_extra.append(rk)
                continue
            proj = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[m.group(2)]
            tgt = dt(f"model.layers.{layer}.mlp.shared_experts.{proj}.weight")
            if tgt in T:
                small_src[rk] = tgt
            else:
                skipped_extra.append(rk)
            continue
        tgt = lw._translate_key(rk)
        if tgt is None:
            skipped_extra.append(rk)
            continue
        layer = int(rk.split(".")[1]) if rk.startswith("layers.") else -1
        if layer >= N_LAYERS:
            skipped_extra.append(rk)
            continue
        if ".attn.indexer." in rk and ".self_attn.indexer." in tgt:
            tgt = f"model.layers.{layer}.self_attn.compressor.indexer." + tgt.split(".self_attn.indexer.", 1)[1]
        tgt = dt(tgt)
        if tgt in T:
            small_src[rk] = tgt
        else:
            skipped_extra.append(rk)

    all_params = dict(model.named_parameters())
    all_params.update(dict(model.named_buffers()))
    loaded = 0

    def _scatter(target_key, full):
        """Distribute a full CPU tensor onto the target's own layout and copy
        it into the local shard.

        Returns True on success.
        """
        nonlocal loaded
        pv = all_params[target_key]
        pd = pv.data if hasattr(pv, "data") else pv
        if isinstance(pd, DTensor):
            d = distribute_tensor(full.contiguous(), pd.device_mesh, pd.placements)
            pd._local_tensor.copy_(d.to_local())
        else:
            pd.copy_(full)
        loaded += 1

    for rk in sorted(small_src):
        tgt = small_src[rk]
        pv = all_params.get(tgt)
        if pv is None:
            skipped_extra.append(rk)
            continue
        pd = pv.data if hasattr(pv, "data") else pv
        target_shape = tuple(pd.shape)
        with safe_open(rk_file[rk], framework="pt", device="cpu") as sf:
            full = sf.get_tensor(rk)
        if tuple(full.shape) == target_shape:
            _scatter(tgt, full)
        elif full.dim() == len(target_shape) and all(a >= b for a, b in zip(full.shape, target_shape)):
            _scatter(tgt, full[tuple(slice(0, b) for b in target_shape)])
        else:
            mismatches.append((rk, tuple(full.shape), target_shape))

    # per-expert weights: local block only
    params = dict(model.named_parameters())
    packed = 0
    open_handles = {}

    def _open(sh):
        h = open_handles.get(sh)
        if h is None:
            h = safe_open(sh, framework="pt", device="cpu")
            open_handles[sh] = h
        return h

    for layer in range(N_LAYERS):
        for proj in ("gate_up_proj", "down_proj"):
            tgt = dt(f"model.layers.{layer}.mlp.experts.{proj}")
            p = params.get(tgt)
            if p is None:
                continue
            pd = p.data
            if not isinstance(pd, DTensor):
                continue  # experts not EP-distributed on this rank
            local_rows = pd._local_tensor.shape[0]
            offset = pd.device_mesh.get_rank() * local_rows
            if proj == "gate_up_proj":
                local_t = torch.empty((local_rows,) + tuple(pd.shape[1:]), dtype=pd.dtype)
                for i in range(local_rows):
                    e = offset + i
                    w1 = exp_src.get((layer, e, "w1"))
                    w3 = exp_src.get((layer, e, "w3"))
                    if w1 is None or w3 is None:
                        continue
                    t1 = _open(rk_file[w1]).get_tensor(w1)
                    t3 = _open(rk_file[w3]).get_tensor(w3)
                    local_t[i] = torch.cat([t1, t3], dim=0).to(dtype=pd.dtype)
            else:
                local_t = torch.empty((local_rows,) + tuple(pd.shape[1:]), dtype=pd.dtype)
                for i in range(local_rows):
                    e = offset + i
                    w2 = exp_src.get((layer, e, "w2"))
                    if w2 is None:
                        continue
                    local_t[i] = _open(rk_file[w2]).get_tensor(w2).to(dtype=pd.dtype)
            pd._local_tensor.copy_(local_t)
            packed += local_rows
    loaded += packed
    logger.info(
        f"deepseek_v4 sharded weights loaded: loaded={loaded} packed={packed} "
        f"skipped_extra={len(skipped_extra)} mismatches={len(mismatches)}"
    )
    return {"loaded": loaded, "packed": packed, "skipped_extra": skipped_extra, "mismatches": mismatches}


def _compose_dtensor_local_indices(shape, device_mesh, placements) -> list:
    """Return the global indices of each dimension owned by this rank.

    ``distribute_tensor`` applies placements left to right, and a
    ``_StridedShard`` already encodes the composed right-to-left sharding
    internally.  Composing in reverse scrambles same-dimension stacks such as
    TP+FSDP or VP+VFSDP: values stay inside the checkpoint but land on the
    wrong rows, which is silent and grows with the layer count.
    """
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    indices = [range(size) for size in shape]
    coordinate = device_mesh.get_coordinate()
    for mesh_dim in range(len(placements)):
        placement = placements[mesh_dim]
        if isinstance(placement, Replicate):
            continue
        if not isinstance(placement, (Shard, _StridedShard)):
            raise RuntimeError(f"Unsupported Qwen4Exp placement: {placement}")
        dim = placement.dim if placement.dim >= 0 else placement.dim + len(indices)
        current = indices[dim]
        rank = coordinate[mesh_dim]
        num_chunks = device_mesh.size(mesh_dim)
        if isinstance(placement, _StridedShard):
            # A strided shard is a regular rank shard inside each of the
            # split_factor outer chunks.  Compose two regular shard offset
            # calculations instead of relying on the newer ALL-offset API.
            local_size, _ = placement.local_shard_size_and_offset(len(current), num_chunks, rank)
            selected = []
            for split_index in range(placement.split_factor):
                outer_size, outer_offset = Shard.local_shard_size_and_offset(
                    len(current), placement.split_factor, split_index
                )
                inner_size, inner_offset = Shard.local_shard_size_and_offset(outer_size, num_chunks, rank)
                start = outer_offset + inner_offset
                selected.extend(current[start : start + inner_size])
        else:
            local_size, offset = placement.local_shard_size_and_offset(len(current), num_chunks, rank)
            selected = [] if local_size == 0 else current[offset : offset + local_size]
        if len(selected) != local_size:
            raise RuntimeError(f"Invalid Qwen4Exp local offsets for placement {placement}")
        indices[dim] = selected
    return indices


def load_qwen4_exp_weights_sharded(model: torch.nn.Module, src_path: str, strict: bool = True) -> dict:
    """Load Qwen4Exp checkpoint data directly into wrapped local shards.

    The model must already have been built on meta, wrapped by FSDPTurbo and
    materialized with ``to_empty``.  Safetensors' slice API keeps both host
    memory and IO proportional to the local shard instead of the global tensor.
    """
    import glob
    import json
    import os

    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    if os.path.isdir(src_path):
        index_path = os.path.join(src_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path, encoding="utf-8") as f:
                weight_map = {key: os.path.join(src_path, shard) for key, shard in json.load(f)["weight_map"].items()}
        else:
            shards = sorted(glob.glob(os.path.join(src_path, "*.safetensors")))
            weight_map = {}
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        weight_map[key] = shard
    else:
        with safe_open(src_path, framework="pt", device="cpu") as sf:
            weight_map = {key: src_path for key in sf.keys()}

    state = model.state_dict()
    skipped_ngram = []
    missing_mtp = []
    missing = []
    targets = {}
    for target_key, target in state.items():
        # Both VP and non-VP PLE tables are materialized by their dedicated
        # loading pass from ngram_embedding.shard_* keys. Their config buffers
        # are also restored separately after to_empty().
        if target_key.endswith("ngram_embedding.weight"):
            skipped_ngram.append(target_key)
            continue

        source_key = target_key
        if source_key not in weight_map and target_key == "lm_head.weight":
            source_key = "model.language_model.embed_tokens.weight"
        if source_key not in weight_map:
            if target_key.startswith("mtp."):
                missing_mtp.append(target_key)
            else:
                missing.append(target_key)
            continue
        targets[target_key] = (source_key, target)

    if strict and missing:
        raise KeyError(f"Qwen4Exp checkpoint is missing {len(missing)} target keys: {missing[:20]}")

    if missing_mtp:
        # from_pretrained used to initialize MTP weights absent from the base
        # checkpoint. Initialize only their owning modules, and teach HF's
        # init.copy_ to shard plain tensors before copying into DTensors.
        from transformers import initialization as hf_init

        original_copy = hf_init.copy_

        def _dtensor_aware_copy(tensor, other):
            if isinstance(tensor, DTensor) and not isinstance(other, DTensor):
                other = distribute_tensor(other, tensor.device_mesh, tensor.placements)
            return original_copy(tensor, other)

        hf_init.copy_ = _dtensor_aware_copy
        try:
            module_names = dict.fromkeys(target_key.rsplit(".", 1)[0] for target_key in missing_mtp)
            for module_name in module_names:
                model._init_weights(model.get_submodule(module_name))
        finally:
            hf_init.copy_ = original_copy

    by_shard = {}
    for target_key, (source_key, target) in targets.items():
        by_shard.setdefault(weight_map[source_key], []).append((target_key, source_key, target))

    def _copy_indexed_slice(source_slice, local_tensor, indices):
        """Copy Cartesian products of contiguous source runs into a non-
        contiguous local shard."""
        import itertools

        runs_by_dim = []
        for dim_indices in indices:
            runs = []
            run_start = 0
            for pos in range(1, len(dim_indices) + 1):
                if pos == len(dim_indices) or dim_indices[pos] != dim_indices[pos - 1] + 1:
                    runs.append((dim_indices[run_start], dim_indices[pos - 1] + 1, run_start, pos))
                    run_start = pos
            runs_by_dim.append(runs)
        for runs in itertools.product(*runs_by_dim):
            source_region = tuple(slice(source_start, source_stop) for source_start, source_stop, _, _ in runs)
            local_region = tuple(slice(local_start, local_stop) for _, _, local_start, local_stop in runs)
            local_tensor[local_region].copy_(source_slice[source_region])

    loaded = 0
    mismatches = []
    with torch.no_grad():
        for shard, items in by_shard.items():
            with safe_open(shard, framework="pt", device="cpu") as sf:
                for target_key, source_key, target in items:
                    source_slice = sf.get_slice(source_key)
                    source_shape = tuple(source_slice.get_shape())
                    target_shape = tuple(target.shape)
                    if len(source_shape) != len(target_shape) or any(
                        source_dim < target_dim for source_dim, target_dim in zip(source_shape, target_shape)
                    ):
                        mismatches.append((source_key, source_shape, target_shape))
                        continue

                    if isinstance(target, DTensor) and any(
                        isinstance(placement, _StridedShard) for placement in target.placements
                    ):
                        local_tensor = target._local_tensor
                        indices = _compose_dtensor_local_indices(target.shape, target.device_mesh, target.placements)
                        if tuple(len(dim_indices) for dim_indices in indices) != tuple(local_tensor.shape):
                            raise RuntimeError(f"Qwen4Exp local index shape mismatch for {target_key}")
                        _copy_indexed_slice(source_slice, local_tensor, indices)
                    else:
                        if isinstance(target, DTensor):
                            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

                            local_shape, global_offset = compute_local_shape_and_global_offset(
                                target_shape, target.device_mesh, target.placements
                            )
                            local_tensor = target._local_tensor
                            region = tuple(
                                slice(offset, offset + size) for offset, size in zip(global_offset, local_shape)
                            )
                        else:
                            local_tensor = target
                            region = tuple(slice(0, size) for size in target_shape)
                        value = source_slice[region] if region else source_slice[()]
                        if tuple(value.shape) != tuple(local_tensor.shape):
                            raise RuntimeError(
                                f"Qwen4Exp local slice shape mismatch for {target_key}: "
                                f"source {tuple(value.shape)}, target {tuple(local_tensor.shape)}"
                            )
                        local_tensor.copy_(value)
                    loaded += 1
                    if loaded % 100 == 0:
                        logger.info(f"[qwen4_exp] loaded {loaded}/{len(targets)} local weight shards")

    if mismatches:
        raise ValueError(f"Qwen4Exp incompatible checkpoint tensors: {mismatches[:20]}")
    logger.info(
        f"[qwen4_exp] sharded weights loaded: loaded={loaded} missing={len(missing)} "
        f"initialized_mtp={len(missing_mtp)} skipped_ngram={len(skipped_ngram)} mismatches=0"
    )
    return {
        "loaded": loaded,
        "missing": missing,
        "missing_mtp": missing_mtp,
        "skipped_ngram": skipped_ngram,
        "mismatches": mismatches,
    }


def __ks(shard_path):
    from safetensors import safe_open

    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        return list(sf.keys())


def load_deepseek_v4_model(
    model_path: str, torch_dtype: torch.dtype, move_to_device: bool = True, build_mode: str = "auto"
):
    """Build the reduced 4-layer/16-expert DeepSeek-V4 model.

    Load novamlx weights when ``model_path`` contains safetensors; otherwise
    keep random initialization.
    """
    import os

    import torch
    from fsdp_turbo.models.deepseek.deepseek_v4 import (
        build_deepseek_v4_model,
        build_deepseek_v4_model_args,
        build_deepseek_v4_model_meta,
        prepare_deepseek_v4_model_for_fsdp,
    )
    from transformers import AutoConfig
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    # Model shape is driven by <model_path>/config.json when present (restores
    # num_hidden_layers / n_routed_experts / compress_ratios / mlp_layer_types
    # per the FSDPTurbo adapter notes — e.g. a 5L/256E truncated profile);
    # otherwise fall back to the adapter's stock 4L/16E reference profile.
    model_args = None
    if model_path and os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "config.json")):
        hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if isinstance(hf_config, DeepseekV4Config):
            model_args = hf_config
    if model_args is None:
        model_args = build_deepseek_v4_model_args()
    _mlt = getattr(model_args, "mlp_layer_types", None)
    if _mlt is not None and len(_mlt) != model_args.num_hidden_layers:
        raise ValueError(
            f"config inconsistency: mlp_layer_types length {len(_mlt)} != "
            f"num_hidden_layers {model_args.num_hidden_layers}"
        )
    logger.info(
        f"deepseek_v4 build profile: layers={model_args.num_hidden_layers} experts={model_args.n_routed_experts}"
    )
    has_weights = bool(
        model_path
        and os.path.isdir(model_path)
        and any(fname.endswith(".safetensors") for fname in os.listdir(model_path))
    )
    if build_mode != "full":
        # Default path: meta skeleton for every workload (random init or real
        # weights). Real weights are filled after the FSDP/EP wrap by
        # load_deepseek_v4_weights_sharded (per-rank local-shard reads);
        # "full" keeps the legacy whole-model CPU build + _pad_load_state.
        model = build_deepseek_v4_model_meta(model_args=model_args)
        model._built_on_meta = True
        if has_weights:
            model._weights_path = model_path
            model._weights_config = model_args
        logger.info(
            f"deepseek_v4 meta skeleton built: layers={model_args.num_hidden_layers} "
            f"experts={model_args.n_routed_experts} "
            f"{'real weights (sharded load after wrap)' if has_weights else 'random init'}"
        )
    else:
        model = build_deepseek_v4_model(model_args=model_args)  # BF16, stock official init
        if has_weights:
            state, stats = _pad_load_state(model, model_path, device="cpu", model_config=model_args)
            model.load_state_dict(state, strict=False)
            # DeepSeek-V4: hash-MoE token->expert map comes from the official
            # 256-expert world; clamp out-of-range expert ids to 1 (same behavior
            # as native train_with_weights.py's tid2eid clip) so the 16-expert
            # build stays valid when gathering experts.
            clamped = 0
            for bn, b in model.named_buffers():
                if bn.endswith("gate.tid2eid"):
                    over = b.data >= model_args.n_routed_experts
                    n_over = int(over.sum())
                    if n_over:
                        b.data[over] = 1
                        clamped += n_over
            logger.info(f"deepseek_v4 tid2eid clamped={clamped}")

            logger.info(
                f"deepseek_v4 real weights loaded: "
                f"loaded={stats['loaded']} packed={stats['packed']} "
                f"missing={len(stats['missing_final'])} extra_skipped={len(stats['skipped_extra'])}"
            )
            if stats.get("skipped_shape_mismatch"):
                logger.warning(f"deepseek_v4 shape mismatches: {stats['skipped_shape_mismatch']}")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        import torch_npu  # noqa: F401

        device = torch.device("npu")
    return prepare_deepseek_v4_model_for_fsdp(
        model, device=device, parameter_dtype=torch_dtype, move_to_device=move_to_device
    )

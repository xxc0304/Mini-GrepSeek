"""Format-gated, v2d, and evidence-gated reward functions for GRPO post-training.

Adapted and extended from the GrepSeek veRL integration reward function (Apache-2.0).
Key extensions implemented in Mini-GrepSeek:
1. Strict segment-aware format gate that strips harness-injected prompts and repairs
   unexecuted trailing ``</tool_call>`` tags without leaking harness text into answers.
2. ``compute_v2d_reward``: thresholded F1 (``f1 >= 0.5``) with a 1.1x natural-final bonus.
3. ``compute_evidence_gated_reward``: removes the natural-final bonus when visible tool
   context lacks word-boundary evidence (suppressing ungrounded guessing) and optionally
   penalizes duplicate ``rg`` queries.
4. ``evaluate_group_ranking``: offline verifier that checks whether a reward function
   causes any preference inversion between grounded-natural-correct target trajectories
   and non-target trajectories inside GRPO groups.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable

from mini_grepseek.scoring import (
    exact_match_score,
    extract_prediction,
    extract_rg_commands,
    has_duplicate_rg,
    has_word_boundary_evidence,
    is_yes_no_question,
    max_f1_score,
)

_HARNESS_PROMPT_RE = re.compile(
    r"user\n(?:Retrieval stops here\.|You must answer NOW\.).*?(?=assistant\n|$)",
    flags=re.DOTALL,
)
_FORMAT_TAGS = ("reason", "think", "tool_call", "tool_response", "answer")
_SPLIT_PATTERN = re.compile(r"(</?(?:reason|think|tool_call|tool_response|answer)>)")
_TAG_PATTERN = re.compile(r"</?(?:reason|think|tool_call|tool_response|answer)>")
_ROLE_MARKERS = {"user", "assistant"}
_CHINESE_CHAR_PATTERN = re.compile(r"[\u4e00-\u9fff]")


def compute_length_penalty(L: int, *, decay_type: str, a: float, L_max: int) -> float:
    """Compute additive length penalty p(L) in [0, a] over [0, L_max]."""
    t = min(max(L, 0), max(L_max, 1)) / max(L_max, 1)
    if decay_type == "linear":
        return a * t
    if decay_type == "quadratic":
        return a * (t**2)
    if decay_type == "exponential":
        return a * (math.exp(t) - 1.0) / (math.e - 1.0)
    if decay_type == "cosine":
        return a * 0.5 * (1.0 - math.cos(math.pi * t))
    raise ValueError(f"Unknown decay_type: {decay_type!r}")


def build_format_text(solution_str: str, segments: list[dict[str, Any]] | None = None) -> str:
    """Reconstruct policy-only transcript text for structural tag validation."""
    if segments:
        chunks: list[str] = []
        after_prefill = False
        for seg in segments:
            source = seg.get("source")
            if source in ("harness", "tool_status"):
                continue
            chunk = str(seg.get("text", ""))
            if source == "tool":
                cut = chunk.find("</tool_response>")
                if cut != -1:
                    chunk = chunk[: cut + len("</tool_response>")]
                after_prefill = False
            elif source == "answer_prefill":
                if not chunk.lstrip().startswith(("<think>", "<reason>")):
                    chunk = "<think>\n" + chunk
                after_prefill = True
            elif source == "model":
                open_call = chunk.rfind("<tool_call")
                if open_call != -1 and chunk.rfind("</tool_call>") < open_call:
                    chunk = chunk[:open_call].rstrip()
                if after_prefill:
                    close = chunk.find("</answer>")
                    if close != -1:
                        chunk = chunk[: close + len("</answer>")]
                    after_prefill = False
                else:
                    stripped = chunk.lstrip()
                    if "</think>" in chunk and not stripped.startswith(("<think>", "<reason>")):
                        chunk = "<think>\n" + chunk
            chunks.append(chunk)
        text = "".join(chunks)
        if not text.strip():
            text = solution_str
    else:
        text = _HARNESS_PROMPT_RE.sub("", solution_str or "")

    parts: list[str] = []
    pos = 0
    for match in re.finditer(r"</tool_call>", text):
        parts.append(text[pos : match.end()])
        rest = text[match.end() :]
        if not re.match(r"\s*(?:user\s*)?<tool_response>", rest):
            parts.append(
                "\n<tool_response>\n"
                '{"status": "error", "error": "tool call not executed: trajectory ended"}\n'
                "</tool_response>\n"
            )
        pos = match.end()
    parts.append(text[pos:])
    return "".join(parts)


def is_valid_sequence(text: str) -> tuple[bool, str]:
    """Strict state-machine validator for multi-turn retrieval transcripts.

    Enforces properly nested ``<think>/<reason>``, ``<tool_call>``, ``<tool_response>``,
    and a terminal ``<answer>...</answer>`` block with no trailing text.
    """
    text = (text or "").strip()
    for tag in _FORMAT_TAGS:
        if len(re.findall(rf"<{tag}>", text)) != len(re.findall(rf"</{tag}>", text)):
            return False, f"Tag mismatch for {tag}"

    parts = _SPLIT_PATTERN.split(text)
    state = "start"
    for part in parts:
        clean_part = part.strip()
        if not clean_part:
            continue
        if _TAG_PATTERN.match(clean_part):
            if state == "end":
                return False, f"Unexpected tag '{clean_part}' after sequence completion"
            if clean_part in ("<reason>", "<think>"):
                if state in ("start", "after_tool_response"):
                    state = "in_reason"
                else:
                    return False, f"Unexpected {clean_part} at state {state}"
            elif clean_part in ("</reason>", "</think>"):
                state = "after_reason" if state == "in_reason" else state
            elif clean_part == "<tool_call>":
                state = "in_tool_call" if state == "after_reason" else state
            elif clean_part == "</tool_call>":
                state = "after_tool_call" if state == "in_tool_call" else state
            elif clean_part == "<tool_response>":
                state = "in_tool_response" if state == "after_tool_call" else state
            elif clean_part == "</tool_response>":
                state = "after_tool_response" if state == "in_tool_response" else state
            elif clean_part == "<answer>":
                state = "in_answer" if state == "after_reason" else state
            elif clean_part == "</answer>":
                state = "end" if state == "in_answer" else state
        else:
            if state == "end":
                return False, f"Invalid trailing content after </answer>: '{clean_part[:20]}...'"
            if state in ("start", "after_reason", "after_tool_call", "after_tool_response"):
                if clean_part.lower() in _ROLE_MARKERS:
                    continue
                return False, f"Unexpected text '{clean_part[:15]}' outside tags at state {state}"
            if state in ("in_reason", "in_tool_call", "in_tool_response", "in_answer"):
                content_only = "".join(clean_part.split())
                if content_only:
                    cn_count = len(_CHINESE_CHAR_PATTERN.findall(content_only))
                    if cn_count / len(content_only) > 0.5:
                        return False, f"Chinese density exceeded in {state}"

    if state == "end":
        return True, "Valid sequence"
    return False, f"Incomplete: ended in {state}"


def grepseek_reward(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any] | None = None,
    *,
    decay_type: str = "linear",
    a: float = 0.05,
    L_max: int = 3072,
    failed_rollout_reward: float = 0.0,
    enable_length_decay: bool = False,
    reward_metric: str = "f1",
    penalty_mode: str = "additive_clamped",
) -> dict[str, Any]:
    """Compute format-gated base reward (EM or F1) with optional length penalty."""
    extra = extra_info or {}
    golds = ground_truth.get("golden_answers") or []
    L = int(extra.get("response_token_count", 0) or 0)
    is_validation = bool(extra.get("is_validation", False))
    invalid_tool_request = bool(extra.get("invalid_tool_request", False))
    segments = extra.get("segments")
    model_text = extra.get("model_text")

    if is_validation:
        enable_length_decay = False

    if invalid_tool_request:
        return {
            "score": 0.0,
            "reward/total": 0.0,
            "reward/em": 0.0,
            "reward/f1": 0.0,
            "reward/format_pass": 0.0,
            "reward/reason": "invalid_tool_request",
        }

    pred = extract_prediction(solution_str, model_text=model_text)
    if not pred:
        return {
            "score": failed_rollout_reward,
            "reward/total": failed_rollout_reward,
            "reward/em": 0.0,
            "reward/f1": 0.0,
            "reward/format_pass": 0.0,
            "reward/reason": "no_extractable_answer",
        }

    fmt_text = build_format_text(solution_str, segments=segments)
    fmt_ok, fmt_reason = is_valid_sequence(fmt_text)
    em = exact_match_score(pred, golds)
    f1 = max_f1_score(pred, golds)
    if not fmt_ok:
        return {
            "score": 0.0,
            "reward/total": 0.0,
            "reward/em": em,
            "reward/f1": f1,
            "reward/format_pass": 0.0,
            "reward/reason": fmt_reason,
        }

    base = em if reward_metric == "em" else f1
    penalty = compute_length_penalty(L, decay_type=decay_type, a=a, L_max=L_max) if enable_length_decay else 0.0
    if penalty_mode == "additive":
        score = base - penalty
    elif penalty_mode == "additive_clamped":
        score = max(0.0, base - penalty)
    elif penalty_mode == "multiplicative":
        score = base * (1.0 - penalty)
    else:
        raise ValueError(f"Unknown penalty_mode: {penalty_mode!r}")

    return {
        "score": float(score),
        "reward/total": float(score),
        "reward/em": float(em),
        "reward/f1": float(f1),
        "reward/format_pass": 1.0,
        "reward/reason": fmt_reason,
    }


def compute_v2d_reward(
    *,
    f1: float,
    format_pass: bool,
    natural_final: bool,
    f1_threshold: float = 0.5,
    natural_multiplier: float = 1.1,
) -> float:
    """Frozen v2d automatic reward: ``(f1 if f1 >= 0.5 else 0) * (1.1 if natural else 1.0)``."""
    if not format_pass or f1 < f1_threshold:
        return 0.0
    return float(f1 * (natural_multiplier if natural_final else 1.0))


def compute_evidence_gated_reward(
    *,
    f1: float,
    format_pass: bool,
    natural_final: bool,
    visible_payloads: Iterable[str],
    golden_answers: Iterable[str],
    commands: Iterable[str] = (),
    f1_threshold: float = 0.5,
    natural_multiplier: float = 1.1,
    dup_rg_penalty: float = 0.05,
    allow_yes_no_bypass: bool = False,
) -> dict[str, Any]:
    """Evidence-gated GRPO reward designed to prevent ungrounded guessing and repeat-rg loops.

    Formula:
        base = f1 if (format_pass and f1 >= f1_threshold) else 0.0
        has_ev = word_boundary_evidence(visible_payloads, golden_answers)
                 (or True if allow_yes_no_bypass and is_yes_no_question)
        mult = natural_multiplier if (natural_final and has_ev) else 1.0
        pen  = dup_rg_penalty if has_duplicate_rg(commands) else 0.0
        score = max(0.0, base * mult - pen) if base > 0 else 0.0

    Notice that an ungrounded natural answer (``natural_final=True`` but ``has_ev=False``)
    strictly loses the ``natural_multiplier`` bonus, ensuring grounded target trajectories
    rank strictly above ungrounded guesses with the same F1.
    """
    if not format_pass or f1 < f1_threshold:
        return {
            "score": 0.0,
            "base": 0.0,
            "has_evidence": False,
            "has_dup_rg": has_duplicate_rg(commands),
            "natural_bonus_applied": False,
        }

    ev = has_word_boundary_evidence(visible_payloads, golden_answers)
    if not ev and allow_yes_no_bypass and is_yes_no_question(golden_answers):
        ev = True

    natural_bonus = bool(natural_final and ev)
    mult = natural_multiplier if natural_bonus else 1.0
    dup = has_duplicate_rg(commands)
    pen = dup_rg_penalty if dup else 0.0
    score = max(0.0, f1 * mult - pen)
    return {
        "score": float(score),
        "base": float(f1),
        "has_evidence": bool(ev),
        "has_dup_rg": bool(dup),
        "natural_bonus_applied": natural_bonus,
    }


def evaluate_group_ranking(
    groups: Iterable[list[dict[str, Any]]],
    score_fn: Callable[[dict[str, Any]], float],
) -> dict[str, Any]:
    """Verify offline ranking alignment across GRPO rollout groups.

    Each trajectory dict must carry a boolean ``is_target`` field (grounded + natural + correct).
    A group containing both target and non-target rollouts is classified as:
    - ``aligned``: every target rollout strictly outscores every non-target rollout,
      or the maximum score belongs exclusively to target rollouts.
    - ``tied``: top score is tied between a target rollout and a non-target rollout.
    - ``inverted``: a non-target rollout strictly outscores the best target rollout.
    """
    stats = {
        "total_groups": 0,
        "groups_with_target_and_nontarget": 0,
        "aligned": 0,
        "tied": 0,
        "inverted": 0,
        "alignment_rate": 0.0,
    }
    for group in groups:
        stats["total_groups"] += 1
        targets = [r for r in group if r.get("is_target")]
        nontargets = [r for r in group if not r.get("is_target")]
        if not targets or not nontargets:
            continue
        stats["groups_with_target_and_nontarget"] += 1
        best_t = max(score_fn(r) for r in targets)
        best_nt = max(score_fn(r) for r in nontargets)
        if best_t > best_nt + 1e-12:
            stats["aligned"] += 1
        elif best_nt > best_t + 1e-12:
            stats["inverted"] += 1
        else:
            stats["tied"] += 1

    denom = stats["groups_with_target_and_nontarget"]
    stats["alignment_rate"] = (stats["aligned"] / denom) if denom else 1.0
    return stats

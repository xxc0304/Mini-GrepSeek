"""Trajectory parsing, EM/F1 scoring, word-boundary evidence matching, and duplicate-rg detection.

Implements the unified evaluation rules established during the Mini-GrepSeek audit:
- Answer extraction operates strictly on model-generated text inside complete
  ``<answer>...</answer>`` tags (never falling back to trailing non-empty lines).
- Strict visible evidence requires matching gold answers with word boundaries inside
  the *truncated* tool payloads that actually entered the model context (eliminating
  false positives from bare substring matches on short answers like "no" or "6").
- Duplicate ``rg`` detection flags repeated normalized retrieval commands within a rollout.
"""

from __future__ import annotations

import collections
import json
import re
import string
from typing import Any, Iterable

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)
_YES_NO_SET = {"yes", "no"}


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation, articles, and extra whitespace (SQuAD/HotpotQA style)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def exact_match_score(prediction: str, golden_answers: Iterable[str]) -> float:
    """Return 1.0 if normalized prediction matches any normalized gold answer, else 0.0."""
    pred_norm = normalize_answer(prediction)
    if not pred_norm:
        return 0.0
    for gold in golden_answers:
        if pred_norm == normalize_answer(str(gold)):
            return 1.0
    return 0.0


def _token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens) if (pred_tokens or gold_tokens) else 0.0
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def max_f1_score(prediction: str, golden_answers: Iterable[str]) -> float:
    """Return the maximum token-level F1 over all candidate gold answers."""
    if not prediction:
        return 0.0
    scores = [_token_f1(prediction, str(g)) for g in golden_answers]
    return max(scores) if scores else 0.0


def extract_prediction(solution_str: str, model_text: str | None = None) -> str:
    """Extract the final plain-text answer from a complete ``<answer>...</answer>`` block.

    When ``model_text`` (concatenation of model-authored segments only) is supplied,
    extraction is restricted to ``model_text`` so injected harness prompts or tool
    payloads can never be misread as the model's answer.
    """
    text = solution_str if model_text is None else model_text
    blocks = _ANSWER_RE.findall(text or "")
    if not blocks:
        return ""
    return blocks[-1].strip()


def is_yes_no_question(golden_answers: Iterable[str]) -> bool:
    """Return True if all non-empty gold answers are yes/no."""
    golds = [normalize_answer(str(g)) for g in golden_answers if str(g).strip()]
    return bool(golds) and all(g in _YES_NO_SET for g in golds)


def has_word_boundary_evidence(
    visible_payloads: Iterable[str],
    golden_answers: Iterable[str],
    *,
    min_chars: int = 2,
) -> bool:
    """Check whether any gold answer appears with word boundaries in visible tool payloads.

    Args:
        visible_payloads: Truncated tool output strings that actually entered model context.
        golden_answers: Reference answers for the question.
        min_chars: Minimum length for a gold string to be matched automatically.
    """
    combined = "\n".join(p for p in visible_payloads if p)
    if not combined:
        return False
    combined_lower = combined.lower()
    for gold in golden_answers:
        g = str(gold).strip()
        if len(g) < min_chars:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(g.lower())}(?!\w)")
        if pattern.search(combined_lower):
            return True
    return False


def extract_rg_commands(text_or_commands: str | Iterable[str]) -> list[str]:
    """Extract normalized retrieval commands from either a command list or raw trajectory text."""
    if not isinstance(text_or_commands, str):
        return [_WHITESPACE_RE.sub(" ", str(c).strip()) for c in text_or_commands if str(c).strip()]

    cmds: list[str] = []
    for raw_block in _TOOL_CALL_RE.findall(text_or_commands):
        cmd = ""
        try:
            obj = json.loads(raw_block)
            if isinstance(obj, dict):
                args = obj.get("arguments", obj)
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    cmd = str(args.get("command") or args.get("query") or "")
        except (json.JSONDecodeError, TypeError, ValueError):
            m = re.search(r'"command"\s*:\s*"([^"]+)"', raw_block)
            if m:
                cmd = m.group(1)
        cmd_norm = _WHITESPACE_RE.sub(" ", cmd.strip())
        if cmd_norm:
            cmds.append(cmd_norm)
    return cmds


def has_duplicate_rg(commands: Iterable[str]) -> bool:
    """Return True if any normalized retrieval command is repeated within the trajectory."""
    seen: set[str] = set()
    for cmd in commands:
        norm = _WHITESPACE_RE.sub(" ", str(cmd).strip())
        if not norm:
            continue
        if norm in seen:
            return True
        seen.add(norm)
    return False


def classify_trajectory(rec: dict[str, Any]) -> dict[str, Any]:
    """Summarize termination mode, natural vs forced answer, and visible tool budgets."""
    model_text = rec.get("model_text")
    if model_text is None:
        model_text = rec.get("response_text") or ""
    has_answer = bool(_ANSWER_RE.search(model_text))
    natural = bool(rec.get("natural_final"))
    answer_only = bool(rec.get("answer_only"))
    reason = str(rec.get("answer_only_reason") or "")
    term = str(rec.get("tool_termination") or "")
    if not term:
        if natural:
            term = "natural_final"
        elif answer_only:
            term = f"answer_only_{reason or 'unknown'}"
        else:
            term = "no_final_answer"

    tool_records = rec.get("tool_records") or []
    visible = [t for t in tool_records if t.get("visible") and not t.get("omitted_reason")]
    return {
        "has_answer": has_answer,
        "natural_final": natural,
        "answer_only_entered": answer_only,
        "answer_only_reason": reason,
        "submitted_final": has_answer,
        "termination": term,
        "visible_tool_returns": len(visible),
        "executed_tool_calls": len(tool_records),
        "tool_tokens_visible": sum(int(t.get("visible_tokens") or 0) for t in visible),
    }

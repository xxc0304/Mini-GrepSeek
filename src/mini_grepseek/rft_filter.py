"""On-policy Rejection Fine-Tuning (RFT) hard-filtering funnel.

Reproduces the exact multi-stage filtering pipeline used on the 500-question
self-sampling pool (4 seeds = 2,000 rollouts -> 446 clean rollouts -> 215 unique
questions after per-qid deduplication).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from mini_grepseek.scoring import (
    exact_match_score,
    extract_prediction,
    extract_rg_commands,
    has_duplicate_rg,
    has_word_boundary_evidence,
    is_yes_no_question,
)


@dataclass
class FunnelStats:
    """Cumulative counts at each stage of the RFT trajectory filter."""

    raw_trajectories: int = 0
    format_ok: int = 0
    natural_final: int = 0
    em_exact: int = 0
    no_duplicate_rg: int = 0
    within_token_limit: int = 0
    evidence_passed: int = 0
    evidence_yes_no_passthrough: int = 0
    evidence_wb_matched: int = 0
    unique_questions: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def filter_rft_trajectories(
    trajectories: Iterable[dict[str, Any]],
    *,
    max_tokens: int = 8192,
    allow_yes_no_passthrough: bool = True,
) -> tuple[list[dict[str, Any]], FunnelStats]:
    """Filter on-policy rollouts through hard quality gates and deduplicate by qid.

    Expected fields per trajectory dict:
        - ``qid``: str
        - ``golden_answers``: list[str]
        - ``format_ok``: bool
        - ``natural_final``: bool
        - ``n_tokens``: int
        - ``final_answer`` (optional; extracted from ``model_text``/``response_text`` if absent)
        - ``commands`` (optional; extracted from ``response_text`` if absent)
        - ``visible_payloads``: list[str] (truncated tool returns actually visible to model)

    When multiple clean rollouts survive for the same ``qid``, the shortest trajectory
    (fewest tokens, tie-broken by fewest retrieval commands) is selected.
    """
    stats = FunnelStats()
    by_qid: dict[str, list[dict[str, Any]]] = {}

    for rec in trajectories:
        stats.raw_trajectories += 1

        if not rec.get("format_ok", False):
            continue
        stats.format_ok += 1

        if not rec.get("natural_final", False):
            continue
        stats.natural_final += 1

        golds = rec.get("golden_answers") or []
        pred = rec.get("final_answer")
        if pred is None:
            pred = extract_prediction(
                str(rec.get("response_text") or ""),
                model_text=rec.get("model_text"),
            )
        if exact_match_score(str(pred), golds) < 1.0:
            continue
        stats.em_exact += 1

        cmds = rec.get("commands")
        if cmds is None:
            cmds = extract_rg_commands(str(rec.get("response_text") or ""))
        if has_duplicate_rg(cmds):
            continue
        stats.no_duplicate_rg += 1

        n_tokens = int(rec.get("n_tokens", 0) or 0)
        if n_tokens > max_tokens:
            continue
        stats.within_token_limit += 1

        payloads = rec.get("visible_payloads") or rec.get("in_context_tool_payloads") or []
        wb_ev = has_word_boundary_evidence(payloads, golds)
        yn = is_yes_no_question(golds)
        if wb_ev:
            stats.evidence_passed += 1
            stats.evidence_wb_matched += 1
            ev_tag = "wb_evidence"
        elif allow_yes_no_passthrough and yn:
            stats.evidence_passed += 1
            stats.evidence_yes_no_passthrough += 1
            ev_tag = "yes_no_passthrough"
        else:
            continue

        enriched = dict(rec)
        enriched["rft_evidence_tag"] = ev_tag
        enriched["rft_num_commands"] = len(cmds)
        by_qid.setdefault(str(rec["qid"]), []).append(enriched)

    selected: list[dict[str, Any]] = []
    for qid in sorted(by_qid):
        cands = by_qid[qid]
        cands.sort(key=lambda r: (int(r.get("n_tokens", 0) or 0), int(r.get("rft_num_commands", 0))))
        selected.append(cands[0])

    stats.unique_questions = len(selected)
    return selected, stats

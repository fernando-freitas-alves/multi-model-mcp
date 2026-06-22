"""Tool implementations: business logic for all MCP tools."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from .client import call_model, call_model_safe
from .config import load_config, resolve_alias


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_messages(
    prompt: str,
    system_prompt: Optional[str] = None,
) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    return msgs


async def _ask_parallel(
    prompt: str,
    aliases: list[str],
    system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Ask all aliases in parallel; failures are isolated per model."""
    tasks = []
    for alias in aliases:
        cfg = resolve_alias(alias)
        msgs = _build_messages(prompt, system_prompt)
        tasks.append(call_model_safe(alias, cfg, msgs, temperature, max_tokens))
    return list(await asyncio.gather(*tasks))


def _format_responses_for_critic(responses: list[dict[str, Any]]) -> str:
    parts = []
    for r in responses:
        alias = r.get("alias", "unknown")
        if r.get("error"):
            parts.append(f"[{alias}] ERROR: {r['error']}")
        else:
            content = r.get("content") or ""
            parts.append(f"[{alias}]\n{content}")
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# ask_model
# ---------------------------------------------------------------------------

async def run_ask_model(
    model_alias: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    cfg = resolve_alias(model_alias)
    msgs = _build_messages(prompt, system_prompt)
    result = await call_model(model_alias, cfg, msgs, temperature, max_tokens)
    return {
        "response": result["content"],
        "metadata": {
            "alias": model_alias,
            "model": result["litellm_model"],
            "latency_seconds": result["latency_seconds"],
            "usage": result.get("usage"),
        },
    }


# ---------------------------------------------------------------------------
# ask_many
# ---------------------------------------------------------------------------

async def run_ask_many(
    prompt: str,
    model_aliases: list[str],
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    responses = await _ask_parallel(prompt, model_aliases, system_prompt, temperature, max_tokens)

    results = []
    for r in responses:
        results.append({
            "alias": r["alias"],
            "model": r.get("litellm_model"),
            "response": r.get("content"),
            "error": r.get("error"),
            "latency_seconds": r.get("latency_seconds"),
            "usage": r.get("usage"),
        })

    succeeded = sum(1 for r in results if r["error"] is None)
    return {
        "prompt": prompt,
        "models_queried": model_aliases,
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "responses": results,
    }


# ---------------------------------------------------------------------------
# reason_together  — strategies
# ---------------------------------------------------------------------------

async def _strategy_independent_then_critique(
    task: str,
    model_aliases: list[str],
    critic_alias: str,
    system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    # Step 1: independent answers
    individual = await _ask_parallel(task, model_aliases, system_prompt, temperature, max_tokens)

    answers_block = _format_responses_for_critic(individual)

    # Step 2: critic synthesizes
    critic_prompt = (
        "Multiple AI models have independently answered the following question.\n\n"
        f"QUESTION:\n{task}\n\n"
        f"RESPONSES:\n{answers_block}\n\n"
        "Your task:\n"
        "1. Identify strengths and weaknesses of each response.\n"
        "2. Note where models agree or disagree.\n"
        "3. Produce a final synthesized answer that combines the best insights.\n\n"
        "Structure your reply as:\n"
        "CRITIQUE: <your assessment of the responses>\n"
        "SYNTHESIS: <your final answer>\n\n"
        "Important: present the synthesis as your best reasoned answer, not as ground truth."
    )
    critic_cfg = resolve_alias(critic_alias)
    critic_msgs = _build_messages(critic_prompt)
    critic_result = await call_model_safe(critic_alias, critic_cfg, critic_msgs, temperature, max_tokens)

    # Parse critique / synthesis from the critic's response
    raw = critic_result.get("content") or ""
    critique_text = ""
    synthesis_text = raw
    if "SYNTHESIS:" in raw:
        parts = raw.split("SYNTHESIS:", 1)
        critique_text = parts[0].replace("CRITIQUE:", "").strip()
        synthesis_text = parts[1].strip()

    return {
        "trace": [
            {"step": 1, "action": "independent_answers", "models": model_aliases},
            {"step": 2, "action": "critique_and_synthesize", "model": critic_alias},
        ],
        "individual_responses": [
            {
                "alias": r["alias"],
                "response": r.get("content"),
                "error": r.get("error"),
                "latency_seconds": r.get("latency_seconds"),
            }
            for r in individual
        ],
        "critique": critique_text,
        "final_answer": synthesis_text,
        "critic_error": critic_result.get("error"),
    }


async def _strategy_debate(
    task: str,
    model_aliases: list[str],
    critic_alias: str,
    rounds: int,
    system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    all_rounds: list[list[dict[str, Any]]] = []

    for round_num in range(rounds):
        if round_num == 0:
            prompt = task
        else:
            prev_answers = _format_responses_for_critic(all_rounds[-1])
            prompt = (
                f"ORIGINAL QUESTION:\n{task}\n\n"
                f"ROUND {round_num} RESPONSES FROM OTHER MODELS:\n{prev_answers}\n\n"
                "Review the responses above and give your refined answer. "
                "You may agree, disagree, or build on other viewpoints — explain your reasoning briefly."
            )

        round_responses = await _ask_parallel(prompt, model_aliases, system_prompt, temperature, max_tokens)
        all_rounds.append(round_responses)

    # Final synthesis by critic
    final_answers = _format_responses_for_critic(all_rounds[-1])
    critic_prompt = (
        f"QUESTION:\n{task}\n\n"
        f"FINAL ROUND RESPONSES (after {rounds} rounds of debate):\n{final_answers}\n\n"
        "Synthesize a final answer that captures the strongest reasoning from this debate."
    )
    critic_cfg = resolve_alias(critic_alias)
    critic_msgs = _build_messages(critic_prompt)
    synthesis = await call_model_safe(critic_alias, critic_cfg, critic_msgs, temperature, max_tokens)

    return {
        "trace": [
            {"step": i + 1, "action": f"debate_round_{i + 1}", "models": model_aliases}
            for i in range(rounds)
        ] + [{"step": rounds + 1, "action": "synthesize", "model": critic_alias}],
        "rounds": [
            [
                {
                    "alias": r["alias"],
                    "response": r.get("content"),
                    "error": r.get("error"),
                }
                for r in round_responses
            ]
            for round_responses in all_rounds
        ],
        "final_answer": (synthesis.get("content") or "").strip(),
        "critic_error": synthesis.get("error"),
    }


async def _strategy_red_team(
    task: str,
    model_aliases: list[str],
    critic_alias: str,
    rounds: int,
    system_prompt: Optional[str],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    if not model_aliases:
        raise ValueError("red_team strategy requires at least one model alias.")

    proposer_alias = model_aliases[0]
    red_teamers = model_aliases[1:] if len(model_aliases) > 1 else model_aliases

    # Step 1: proposer generates initial answer
    proposer_cfg = resolve_alias(proposer_alias)
    initial_msgs = _build_messages(task, system_prompt)
    initial_result = await call_model_safe(proposer_alias, proposer_cfg, initial_msgs, temperature, max_tokens)
    initial_answer = initial_result.get("content") or ""

    all_critiques: list[dict] = []
    current_answer = initial_answer

    for round_num in range(rounds):
        # Red teamers attack current answer
        attack_prompt = (
            f"QUESTION:\n{task}\n\n"
            f"PROPOSED ANSWER:\n{current_answer}\n\n"
            "Find specific flaws, gaps, errors, or weaknesses in this answer. "
            "Be concrete and constructive. If the answer is sound, say so."
        )
        attacks = await _ask_parallel(attack_prompt, red_teamers, None, temperature, max_tokens)
        round_critiques = [
            {"alias": r["alias"], "critique": r.get("content"), "error": r.get("error")}
            for r in attacks
        ]
        all_critiques.extend(round_critiques)

        # Proposer revises
        critiques_block = "\n\n".join(
            f"[{c['alias']}]: {c['critique'] or c['error']}"
            for c in round_critiques
        )
        revise_prompt = (
            f"QUESTION:\n{task}\n\n"
            f"YOUR PREVIOUS ANSWER:\n{current_answer}\n\n"
            f"CRITIQUES FROM REVIEWERS:\n{critiques_block}\n\n"
            "Revise your answer to address the valid critiques. "
            "Explain briefly what you changed and why."
        )
        revised = await call_model_safe(proposer_alias, proposer_cfg, _build_messages(revise_prompt), temperature, max_tokens)
        current_answer = revised.get("content") or current_answer

    # Final synthesis if critic differs from proposer
    if critic_alias != proposer_alias:
        synth_prompt = (
            f"QUESTION:\n{task}\n\n"
            f"FINAL ANSWER (after {rounds} red-team revision rounds):\n{current_answer}\n\n"
            "Evaluate this answer and produce a polished final version."
        )
        critic_cfg = resolve_alias(critic_alias)
        synth_result = await call_model_safe(critic_alias, critic_cfg, _build_messages(synth_prompt), temperature, max_tokens)
        final_answer = synth_result.get("content") or current_answer
        critic_used = critic_alias
    else:
        final_answer = current_answer
        critic_used = proposer_alias

    return {
        "trace": [
            {"step": 1, "action": "initial_proposal", "model": proposer_alias},
            *[
                {"step": i + 2, "action": f"red_team_round_{i + 1}", "red_teamers": red_teamers, "proposer": proposer_alias}
                for i in range(rounds)
            ],
            {"step": rounds + 2, "action": "final_synthesis", "model": critic_used},
        ],
        "proposer": proposer_alias,
        "red_teamers": red_teamers,
        "initial_proposal": initial_result.get("content"),
        "critiques": all_critiques,
        "final_answer": final_answer,
    }


async def run_reason_together(
    task: str,
    model_aliases: list[str],
    critic_model_alias: Optional[str] = None,
    rounds: int = 1,
    strategy: str = "independent_then_critique",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    cfg = load_config()

    if not model_aliases:
        raise ValueError("model_aliases must contain at least one alias.")

    critic_alias = critic_model_alias or model_aliases[0]
    rounds = max(1, rounds)

    if strategy == "independent_then_critique":
        result = await _strategy_independent_then_critique(
            task, model_aliases, critic_alias, system_prompt, temperature, max_tokens
        )
    elif strategy == "debate":
        result = await _strategy_debate(
            task, model_aliases, critic_alias, rounds, system_prompt, temperature, max_tokens
        )
    elif strategy == "red_team":
        result = await _strategy_red_team(
            task, model_aliases, critic_alias, rounds, system_prompt, temperature, max_tokens
        )
    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. Valid: independent_then_critique, debate, red_team"
        )

    return {
        "task": task,
        "strategy": strategy,
        "models_used": model_aliases,
        "critic": critic_alias,
        "rounds": rounds,
        **result,
    }


# ---------------------------------------------------------------------------
# critique_answer
# ---------------------------------------------------------------------------

async def run_critique_answer(
    question: str,
    draft_answer: str,
    model_aliases: list[str],
    temperature: float = 0.7,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    critique_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"DRAFT ANSWER:\n{draft_answer}\n\n"
        "Critique this answer:\n"
        "1. What is correct or well-reasoned?\n"
        "2. What is wrong, missing, or unclear?\n"
        "3. How would you improve it?\n\n"
        "Be specific and constructive. Do not rewrite the answer — only critique it."
    )

    responses = await _ask_parallel(critique_prompt, model_aliases, None, temperature, max_tokens)

    critiques = [
        {
            "alias": r["alias"],
            "critique": r.get("content"),
            "error": r.get("error"),
        }
        for r in responses
    ]

    # Collect suggested improvements inline in each critique (no extra call needed)
    return {
        "question": question,
        "draft_answer": draft_answer,
        "critiques": critiques,
        "models_used": model_aliases,
        "succeeded": sum(1 for c in critiques if c["error"] is None),
    }


# ---------------------------------------------------------------------------
# pick_best_answer
# ---------------------------------------------------------------------------

async def run_pick_best_answer(
    question: str,
    candidate_answers: list[str],
    judge_model_alias: Optional[str] = None,
    rubric: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    if not candidate_answers:
        raise ValueError("candidate_answers must be non-empty.")

    # Default judge: first alias in config
    from .config import list_aliases
    if judge_model_alias is None:
        aliases = list_aliases()
        if not aliases:
            raise ValueError("No models configured. Set judge_model_alias or populate models.yaml.")
        judge_model_alias = aliases[0]

    candidates_block = "\n\n".join(
        f"ANSWER {i + 1}:\n{ans}" for i, ans in enumerate(candidate_answers)
    )

    rubric_section = f"\nEvaluation rubric:\n{rubric}\n" if rubric else ""

    judge_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"CANDIDATE ANSWERS:\n{candidates_block}\n"
        f"{rubric_section}\n"
        "Rank these answers from best to worst. For each answer, assign a score 1–10 and explain why.\n"
        "Then state which is the WINNER and provide a brief explanation of its key strengths.\n\n"
        "Format:\n"
        "RANKING: <list each answer number with score, e.g. Answer 2 (9/10) > Answer 1 (7/10) > ...>\n"
        "WINNER: <answer number>\n"
        "EXPLANATION: <why the winner is best>\n"
        "SCORES: <score for each answer in order>\n"
    )

    judge_cfg = resolve_alias(judge_model_alias)
    msgs = _build_messages(judge_prompt)
    result = await call_model_safe(judge_model_alias, judge_cfg, msgs, temperature, max_tokens)

    raw = result.get("content") or ""

    # Light parse of the structured output
    winner_idx = None
    ranking_text = ""
    explanation_text = ""

    for line in raw.splitlines():
        line = line.strip()
        if line.upper().startswith("WINNER:"):
            val = line.split(":", 1)[1].strip()
            # extract first digit
            digits = [c for c in val if c.isdigit()]
            if digits:
                winner_idx = int(digits[0]) - 1  # 0-based
        elif line.upper().startswith("RANKING:"):
            ranking_text = line.split(":", 1)[1].strip()
        elif line.upper().startswith("EXPLANATION:"):
            explanation_text = line.split(":", 1)[1].strip()

    winner_answer = candidate_answers[winner_idx] if winner_idx is not None and 0 <= winner_idx < len(candidate_answers) else None

    return {
        "question": question,
        "judge": judge_model_alias,
        "num_candidates": len(candidate_answers),
        "winner_index": winner_idx,
        "winner_answer": winner_answer,
        "ranking": ranking_text or raw,
        "explanation": explanation_text,
        "full_judge_output": raw,
        "judge_error": result.get("error"),
    }

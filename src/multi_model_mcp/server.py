"""FastMCP server — registers all tools and wires up the stdio transport."""

from __future__ import annotations

import os
from typing import Annotated, Optional

from dotenv import load_dotenv
from fastmcp import FastMCP
from pydantic import Field

from .config import list_aliases, load_config
from .tools import (
    run_ask_many,
    run_ask_model,
    run_critique_answer,
    run_pick_best_answer,
    run_reason_together,
)

load_dotenv()

mcp = FastMCP(
    "multi-model-mcp",
    instructions=(
        "Sub-agent reasoning tools that delegate prompts to multiple LLM providers "
        "(OpenAI, Anthropic, Gemini, Groq, Ollama, OpenRouter, …) via LiteLLM. "
        "Supports single queries, parallel queries, multi-round debate, red-teaming, "
        "critique, and answer ranking. Models are configured in models.yaml."
    ),
)


# ---------------------------------------------------------------------------
# Tool: ask_model
# ---------------------------------------------------------------------------

@mcp.tool(
    name="ask_model",
    description=(
        "Send a prompt to a single configured model and return its response. "
        "Use this for a direct query to a specific provider/model."
    ),
)
async def ask_model(
    model_alias: Annotated[str, Field(description="Model alias from models.yaml (e.g. 'gpt', 'claude', 'gemini')")],
    prompt: Annotated[str, Field(description="The prompt / question to send.")],
    system_prompt: Annotated[Optional[str], Field(description="Optional system prompt.")] = None,
    temperature: Annotated[float, Field(description="Sampling temperature (0–2). Default 0.7.", ge=0, le=2)] = 0.7,
    max_tokens: Annotated[int, Field(description="Max tokens in the response. Default 2048.", gt=0)] = 2048,
) -> dict:
    return await run_ask_model(model_alias, prompt, system_prompt, temperature, max_tokens)


# ---------------------------------------------------------------------------
# Tool: ask_many
# ---------------------------------------------------------------------------

@mcp.tool(
    name="ask_many",
    description=(
        "Send the same prompt to multiple models in parallel. "
        "Returns one response per model. Individual failures are isolated — "
        "one model failing does not prevent others from responding."
    ),
)
async def ask_many(
    prompt: Annotated[str, Field(description="The prompt to send to all models.")],
    model_aliases: Annotated[list[str], Field(description="List of model aliases to query in parallel.")],
    system_prompt: Annotated[Optional[str], Field(description="Optional system prompt applied to all models.")] = None,
    temperature: Annotated[float, Field(description="Sampling temperature (0–2). Default 0.7.", ge=0, le=2)] = 0.7,
    max_tokens: Annotated[int, Field(description="Max tokens per response. Default 2048.", gt=0)] = 2048,
) -> dict:
    return await run_ask_many(prompt, model_aliases, system_prompt, temperature, max_tokens)


# ---------------------------------------------------------------------------
# Tool: reason_together
# ---------------------------------------------------------------------------

@mcp.tool(
    name="reason_together",
    description=(
        "Multi-step reasoning workflow across multiple models. "
        "Strategies:\n"
        "  • independent_then_critique (default): models answer independently, then a critic synthesizes.\n"
        "  • debate: models see each other's answers and refine over N rounds, then a critic synthesizes.\n"
        "  • red_team: proposer answers, others attack it, proposer revises — repeated for N rounds.\n"
        "Returns a trace, individual responses, and a final synthesized answer. "
        "The final answer is presented as synthesis, not ground truth."
    ),
)
async def reason_together(
    task: Annotated[str, Field(description="The question or task to reason about.")],
    model_aliases: Annotated[list[str], Field(description="Model aliases to use as reasoners.")],
    critic_model_alias: Annotated[Optional[str], Field(
        description="Alias of the model that critiques / synthesizes. Defaults to the first model in model_aliases."
    )] = None,
    rounds: Annotated[int, Field(description="Number of debate/revision rounds (used by 'debate' and 'red_team'). Default 1.", ge=1, le=5)] = 1,
    strategy: Annotated[str, Field(
        description="Strategy: 'independent_then_critique' | 'debate' | 'red_team'. Default 'independent_then_critique'."
    )] = "independent_then_critique",
    system_prompt: Annotated[Optional[str], Field(description="Optional system prompt for all reasoner calls.")] = None,
    temperature: Annotated[float, Field(description="Sampling temperature. Default 0.7.", ge=0, le=2)] = 0.7,
    max_tokens: Annotated[int, Field(description="Max tokens per call. Default 2048.", gt=0)] = 2048,
) -> dict:
    return await run_reason_together(
        task, model_aliases, critic_model_alias, rounds, strategy, system_prompt, temperature, max_tokens
    )


# ---------------------------------------------------------------------------
# Tool: critique_answer
# ---------------------------------------------------------------------------

@mcp.tool(
    name="critique_answer",
    description=(
        "Ask one or more models to critique a draft answer to a question. "
        "Returns per-model critiques with identified weaknesses and suggested improvements. "
        "Useful for improving a draft before finalizing it."
    ),
)
async def critique_answer(
    question: Annotated[str, Field(description="The original question the draft answer is responding to.")],
    draft_answer: Annotated[str, Field(description="The draft answer to be critiqued.")],
    model_aliases: Annotated[list[str], Field(description="Models to use as critics.")],
    temperature: Annotated[float, Field(description="Sampling temperature. Default 0.7.", ge=0, le=2)] = 0.7,
    max_tokens: Annotated[int, Field(description="Max tokens per critique. Default 2048.", gt=0)] = 2048,
) -> dict:
    return await run_critique_answer(question, draft_answer, model_aliases, temperature, max_tokens)


# ---------------------------------------------------------------------------
# Tool: pick_best_answer
# ---------------------------------------------------------------------------

@mcp.tool(
    name="pick_best_answer",
    description=(
        "Given multiple candidate answers to a question, ask a judge model to rank them "
        "and identify the best one. Returns winner, ranking, and explanation."
    ),
)
async def pick_best_answer(
    question: Annotated[str, Field(description="The question the candidate answers are responding to.")],
    candidate_answers: Annotated[list[str], Field(description="List of candidate answers to rank.")],
    judge_model_alias: Annotated[Optional[str], Field(
        description="Model to act as judge. Defaults to the first model in models.yaml."
    )] = None,
    rubric: Annotated[Optional[str], Field(
        description="Optional evaluation rubric (e.g. 'Prioritize accuracy over brevity')."
    )] = None,
    temperature: Annotated[float, Field(description="Sampling temperature for the judge. Default 0.2.", ge=0, le=2)] = 0.2,
    max_tokens: Annotated[int, Field(description="Max tokens for the judge response. Default 2048.", gt=0)] = 2048,
) -> dict:
    return await run_pick_best_answer(question, candidate_answers, judge_model_alias, rubric, temperature, max_tokens)


# ---------------------------------------------------------------------------
# Tool: list_models
# ---------------------------------------------------------------------------

@mcp.tool(
    name="list_models",
    description="List all model aliases available in the current models.yaml configuration.",
)
async def list_models() -> dict:
    cfg = load_config()
    models = {
        alias: {
            "litellm_model": m.litellm_model,
            "description": m.description,
            "timeout": m.timeout,
        }
        for alias, m in cfg.models.items()
    }
    return {"available_models": models, "count": len(models)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

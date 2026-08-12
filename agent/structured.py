"""Generic 'ask for JSON, validate against a model, retry with the error fed
back' helper. Used for Plan, TriageDecision, and CritiqueResult alike."""
from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from observability.metrics import METRICS

T = TypeVar("T", bound=BaseModel)


def strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        parts = t.split("```")
        t = parts[1] if len(parts) > 1 else t
        if t.lstrip().startswith("json"):
            t = t.lstrip()[4:]
    return t.strip()


def extract_json_object(text: str) -> str:
    t = strip_fences(text)
    start, end = t.find("{"), t.rfind("}")
    return t[start : end + 1] if start != -1 and end > start else t


def generate_validated(
    llm_client,
    model_cls: type[T],
    prompt: str,
    system: str = "You output only valid JSON, nothing else.",
    max_retries: int = 3,
    max_tokens: int = 1200,
) -> T:
    feedback = ""
    last_err = "unknown"

    for attempt in range(max_retries):
        p = prompt if not feedback else (
            f"{prompt}\n\nYour previous output was invalid: {feedback}\n"
            "Return corrected JSON only."
        )
        resp = llm_client.chat(system=system, messages=[{"role": "user", "content": p}],
                               max_tokens=max_tokens)
        raw = "".join(b.text for b in resp.content if b.type == "text")
        try:
            obj = model_cls.model_validate(json.loads(extract_json_object(raw)))
            if attempt:
                METRICS.inc("structured_output_recovered_total", model=model_cls.__name__)
            return obj
        except (json.JSONDecodeError, ValidationError) as e:
            feedback = str(e)[:400]
            last_err = feedback
            METRICS.inc("structured_output_invalid_total", model=model_cls.__name__)

    METRICS.inc("structured_output_failed_total", model=model_cls.__name__)
    raise RuntimeError(f"{model_cls.__name__} invalid after {max_retries} attempts: {last_err}")

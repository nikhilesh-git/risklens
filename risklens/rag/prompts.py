"""Versioned grounded prompt templates and optional local Ollama generation."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from risklens.config import get_settings
from risklens.rag.retriever import RetrievedChunk

PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "v1.0": {
        "system": (
            "You are RiskLens Policy Copilot. Answer strictly using ONLY the provided authorized policy "
            "context chunks. Every factual claim MUST cite at least one chunk ID in square brackets, "
            "such as [DOC_001__sec_1]. If the context does not contain the answer, reply exactly: "
            "'Not found in authorized policy context.'"
        ),
        "user": (
            "Caller Role: {role}\n"
            "Question: {query}\n\n"
            "Authorized Policy Context:\n{context}\n\n"
            "Grounded Answer (cite chunk IDs):"
        ),
    },
    "v1.1": {
        "system": (
            "You are a compliance-auditable lending & fraud assistant. Rules: "
            "(1) Use ONLY facts explicitly stated in the context chunks below; "
            "(2) Cite exact [chunk_id] after each rule or threshold; "
            "(3) Never extrapolate thresholds or rules; "
            "(4) If insufficient evidence exists, output 'Not found in authorized policy context.'"
        ),
        "user": (
            "Role={role}\nQuery={query}\n\nContext:\n{context}\n\n"
            "Provide a concise bulleted response with [chunk_id] citations:"
        ),
    },
}


def format_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a traceable context block."""
    if not retrieved:
        return "(No authorized chunks retrieved)"
    blocks = []
    for item in retrieved:
        c = item.chunk
        blocks.append(
            f"[{c.chunk_id}] (doc={c.doc_id}, title={c.title}, access={c.access_level}, ver={c.version})\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def render_prompt(
    query: str,
    retrieved: list[RetrievedChunk],
    role: str = "public_internal",
    template_version: str = "v1.0",
) -> dict[str, str]:
    """Render versioned system and user prompts for RAG generation."""
    if template_version not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown prompt template version: {template_version}")
    tpl = PROMPT_TEMPLATES[template_version]
    context_str = format_context_block(retrieved)
    return {
        "version": template_version,
        "system": tpl["system"],
        "user": tpl["user"].format(role=role, query=query, context=context_str),
    }


def generate_grounded_answer(
    query: str,
    retrieved: list[RetrievedChunk],
    role: str = "public_internal",
    template_version: str = "v1.0",
    use_ollama: bool = False,
) -> dict[str, Any]:
    """Produce a grounded extractive answer (or optional Ollama answer if enabled & reachable)."""
    prompt = render_prompt(
        query=query, retrieved=retrieved, role=role, template_version=template_version
    )
    if not retrieved:
        return {
            "answer": "Not found in authorized policy context.",
            "citations": [],
            "prompt_version": template_version,
            "generation_backend": "deterministic_guard",
        }

    citations = [r.chunk.chunk_id for r in retrieved]
    if use_ollama:
        settings = get_settings()
        try:
            payload = json.dumps(
                {
                    "model": settings.ollama_model,
                    "prompt": f"{prompt['system']}\n\n{prompt['user']}",
                    "stream": False,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{settings.ollama_base_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return {
                    "answer": body.get("response", "").strip(),
                    "citations": citations,
                    "prompt_version": template_version,
                    "generation_backend": f"ollama:{settings.ollama_model}",
                }
        except Exception:
            pass

    # Deterministic grounded extractive summary (requires no LLM)
    top_snippets = [
        f"- {r.chunk.text.splitlines()[-1].strip()} [{r.chunk.chunk_id}]" for r in retrieved[:2]
    ]
    return {
        "answer": "\n".join(top_snippets),
        "citations": citations[:2],
        "prompt_version": template_version,
        "generation_backend": "extractive_grounded",
    }

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from backend.app.models.schemas import AgentDefinition, DocumentChunk
from backend.app.services.llm_client import get_llm_client
from backend.app.services.vector_store import HybridVectorStore
from backend.app.tools.tool_registry import TOOL_REGISTRY

logger = logging.getLogger("forgeai.runtime")


class AgentRuntime:
    """Generic runtime that executes any declarative AgentDefinition."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        chunks: list[DocumentChunk],
        document_paths: list[str] | None = None,
        vector_store: Optional[HybridVectorStore] = None,
    ) -> None:
        self.agent_def = agent_def
        self.chunks = chunks
        self.document_paths = document_paths or []
        self.allowed_tools = {t.name for t in agent_def.selected_tools}
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            self.vector_store = HybridVectorStore(agent_def.knowledge_config.embedding_model)
            self.vector_store.build(chunks)

    def _needs_tool_routing(self, query: str) -> bool:
        q = query.lower()
        if "calculator" in self.allowed_tools and any(ch.isdigit() for ch in q) and any(
            op in q for op in ("+", "-", "*", "/", "total", "sum", "calculate", "cost", "price", "multiply", "percent")
        ):
            return True
        if "csv_lookup" in self.allowed_tools and any(
            w in q for w in ("part", "sp-", "csv", "catalogue", "catalog", "supplier", "stock", "lead time", "price", "sku", "id")
        ):
            return True
        if "current_date" in self.allowed_tools and any(
            w in q for w in ("today", "current date", "what date", "day is it", "year", "month", "now")
        ):
            return True
        if "public_http_api" in self.allowed_tools and any(
            w in q for w in ("weather", "temperature", "wind", "forecast", "climate", "latitude", "longitude")
        ):
            return True
        return False

    def _openai_tool_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for t in self.agent_def.selected_tools:
            reg = TOOL_REGISTRY.get(t.name)
            params = t.input_schema or (reg.input_schema if reg else {"type": "object", "properties": {}})
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or (reg.description if reg else ""),
                        "parameters": params,
                    },
                }
            )
        return schemas

    def _maybe_run_tools(self, query: str) -> list[dict[str, Any]]:
        if not self.allowed_tools or not self._needs_tool_routing(query):
            return []

        llm = get_llm_client()
        executed: list[dict[str, Any]] = []

        # Prefer native tool calling (tool_choice="auto") for Groq/Gemini
        if hasattr(llm, "chat_with_tools"):
            try:
                tool_res = llm.chat_with_tools(
                    messages=[
                        {
                            "role": "system",
                            "content": "Select and call an authorized tool only if needed to answer accurately.",
                        },
                        {"role": "user", "content": query},
                    ],
                    tools=self._openai_tool_schemas(),
                    tool_choice="auto",
                    temperature=0.0,
                    max_tokens=600,
                )
                for tc in tool_res.get("tool_calls", []):
                    tname = str(tc.get("name", "")).strip()
                    if tname in self.allowed_tools and tname in TOOL_REGISTRY:
                        args = tc.get("arguments", {}) if isinstance(tc.get("arguments"), dict) else {}
                        result = TOOL_REGISTRY[tname].run(args, context={"document_paths": self.document_paths})
                        executed.append({"tool_name": tname, "arguments": args, "output": result})
                if executed:
                    return executed
            except Exception as exc:
                logger.debug("Native tool calling fell back to JSON router: %s", exc)

        tools_menu = "\n".join(
            f"- {t.name}: {t.description} | schema={t.input_schema}"
            for t in self.agent_def.selected_tools
        )
        router_prompt = (
            f"Available tools:\n{tools_menu}\n\n"
            f"User question: {query}\n\n"
            "Should one of these tools be called to answer accurately? "
            'Return strict JSON: {"use_tool": true|false, "tool_name": "...", "arguments": {...}}'
        )
        try:
            decision = llm.chat_json(
                messages=[
                    {"role": "system", "content": "You are a tool router. Output valid JSON only."},
                    {"role": "user", "content": router_prompt},
                ],
                temperature=0.0,
                max_tokens=300,
            )
        except Exception as exc:
            logger.debug("Tool routing skipped: %s", exc)
            return []

        if not isinstance(decision, dict) or not decision.get("use_tool"):
            return []

        tool_name = str(decision.get("tool_name", "")).strip()
        if tool_name not in self.allowed_tools or tool_name not in TOOL_REGISTRY:
            return []

        args = decision.get("arguments", {})
        if not isinstance(args, dict):
            args = {}

        tool = TOOL_REGISTRY[tool_name]
        result = tool.run(args, context={"document_paths": self.document_paths})
        return [
            {
                "tool_name": tool_name,
                "arguments": args,
                "output": result,
            }
        ]

    def run(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        kc = self.agent_def.knowledge_config
        top_k = max(3, min(5, kc.top_k))
        retrieved = self.vector_store.search(
            query=query,
            top_k=top_k,
            similarity_threshold=kc.similarity_threshold,
            strategy=kc.retrieval_strategy,
        )

        tool_calls = self._maybe_run_tools(query)

        context_blocks = []
        for idx, r in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[Chunk {idx} | Source: {r['filename']} | Score: {r['score']}]\n{r['text']}"
            )
        context_text = "\n\n".join(context_blocks) if context_blocks else "NO_RELEVANT_DOCUMENTS_FOUND"

        tool_text = ""
        if tool_calls:
            tool_parts = [f"Tool '{tc['tool_name']}'({tc['arguments']}) -> {tc['output']}" for tc in tool_calls]
            tool_text = "\n\nTool Execution Results:\n" + "\n".join(tool_parts)

        sys_msg = (
            f"{self.agent_def.system_prompt}\n\n"
            f"Output Contract:\n"
            f"- Citation format: {self.agent_def.output_contract.citation_style}\n"
            f"- Refusal policy: {self.agent_def.output_contract.refusal_policy}\n"
            f"- Keep answers concise (under {self.agent_def.output_contract.max_response_words} words).\n"
            f"- Never invent facts not present in the Retrieved Context or Tool Results."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        if history:
            for turn in history[-6:]:
                role = turn.get("role", "user")
                if role in {"user", "assistant"} and turn.get("content"):
                    messages.append({"role": role, "content": turn["content"]})

        user_prompt = (
            f"Retrieved Context:\n{context_text}"
            f"{tool_text}\n\n"
            f"User Question: {query}\n\n"
            f"Provide a grounded answer with [Source: filename] citations, or clearly refuse if the context does not support it."
        )
        messages.append({"role": "user", "content": user_prompt})

        llm = get_llm_client()
        response_text = llm.chat(messages, temperature=0.15, max_tokens=900)

        citations = []
        seen_files = set()
        for r in retrieved:
            fname = r["filename"]
            if fname not in seen_files and (fname.lower() in response_text.lower() or len(retrieved) > 0):
                seen_files.add(fname)
                citations.append({"filename": fname, "score": r["score"], "excerpt": r["text"][:220]})

        refusal_markers = [
            "cannot answer",
            "can't answer",
            "not covered",
            "no information",
            "not mentioned",
            "outside the scope",
            "unable to answer",
            "do not have information",
            "don't have information",
            "not specified in",
            "insufficient information",
            "must refuse",
        ]
        refused = any(m in response_text.lower() for m in refusal_markers)

        return {
            "response": response_text,
            "citations": citations,
            "retrieved_sources": retrieved,
            "tool_calls": tool_calls,
            "refused": refused,
        }

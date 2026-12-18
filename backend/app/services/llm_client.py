from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from backend.app.config import get_settings

logger = logging.getLogger("forgeai.llm")


class LLMError(RuntimeError):
    """Base error for LLM operations."""


class LLMNotConfiguredError(LLMError):
    """Raised when no LLM provider is configured or reachable."""


def _to_lc_messages(messages: list[dict[str, str]]) -> list[BaseMessage]:
    lc_msgs: list[BaseMessage] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            lc_msgs.append(SystemMessage(content=content))
        elif role == "assistant":
            lc_msgs.append(AIMessage(content=content))
        else:
            lc_msgs.append(HumanMessage(content=content))
    return lc_msgs


class LLMClient:
    """LangChain-backed LLM client with primary (Groq) + automatic fallback (Gemini)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.telemetry: dict[str, Any] = {
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
        }

    def reset_telemetry(self) -> None:
        self.telemetry = {
            "api_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
        }

    def get_telemetry(self) -> dict[str, Any]:
        return {
            **self.telemetry,
            "total_latency_ms": round(float(self.telemetry["total_latency_ms"]), 2),
        }

    def _record_usage(self, resp: Any, elapsed_ms: float) -> None:
        self.telemetry["api_calls"] += 1
        self.telemetry["total_latency_ms"] += elapsed_ms
        usage = getattr(resp, "usage_metadata", None) or {}
        if not usage and hasattr(resp, "response_metadata"):
            usage = (resp.response_metadata or {}).get("token_usage", {}) or {}
        p_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        self.telemetry["prompt_tokens"] += p_tok
        self.telemetry["completion_tokens"] += c_tok
        self.telemetry["total_tokens"] += t_tok

    def refresh_settings(self) -> None:
        self.settings = get_settings()

    def _provider_info(self, provider: str) -> tuple[bool, str]:
        p = provider.lower()
        if p == "groq":
            ok = bool(self.settings.groq_api_key.strip())
            return ok, self.settings.groq_model
        if p == "gemini":
            ok = bool(self.settings.gemini_api_key.strip())
            return ok, self.settings.gemini_model
        if p == "ollama":
            try:
                with httpx.Client(timeout=2.5) as client:
                    ok = client.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags").status_code == 200
            except Exception:
                ok = False
            return ok, self.settings.ollama_model
        ok = bool(self.settings.openai_api_key.strip())
        return ok, self.settings.forgeai_model

    def get_status(self) -> dict[str, Any]:
        self.refresh_settings()
        primary = self.settings.forgeai_llm_provider.lower()
        fallback = self.settings.forgeai_fallback_provider.lower()
        p_ok, p_model = self._provider_info(primary)
        f_ok, f_model = self._provider_info(fallback) if fallback and fallback != "none" else (False, "")

        reachable = p_ok or f_ok
        if p_ok and f_ok:
            msg = f"Primary {primary} ({p_model}) + Fallback {fallback} ({f_model}) ready."
        elif p_ok:
            msg = f"Primary {primary} ({p_model}) ready (no fallback key set)."
        elif f_ok:
            msg = f"Primary {primary} unconfigured; using fallback {fallback} ({f_model})."
        else:
            msg = (
                f"No LLM API key configured. Set GROQ_API_KEY (primary) and/or GEMINI_API_KEY (fallback) "
                "in Settings or environment variables."
            )

        return {
            "provider": primary,
            "model": p_model,
            "fallback_provider": fallback,
            "fallback_model": f_model,
            "base_url": self.settings.groq_base_url if primary == "groq" else self.settings.openai_base_url,
            "configured": reachable,
            "reachable": reachable,
            "message": msg,
        }

    def _build_chat_model(
        self,
        provider: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Any:
        p = provider.lower()
        if p == "ollama":
            kwargs: dict[str, Any] = {
                "model": self.settings.ollama_model,
                "base_url": self.settings.ollama_base_url.rstrip("/"),
                "temperature": temperature,
                "num_predict": max_tokens,
            }
            if json_mode:
                kwargs["format"] = "json"
            return ChatOllama(**kwargs)

        if p == "groq":
            api_key = self.settings.groq_api_key.strip()
            model = self.settings.groq_model
            base_url = self.settings.groq_base_url.rstrip("/")
        elif p == "gemini":
            api_key = self.settings.gemini_api_key.strip()
            model = self.settings.gemini_model
            base_url = self.settings.gemini_base_url.rstrip("/")
        else:
            api_key = self.settings.openai_api_key.strip()
            model = self.settings.forgeai_model
            base_url = self.settings.openai_base_url.rstrip("/")

        if not api_key:
            raise LLMNotConfiguredError(f"API key missing for provider '{p}'.")

        model_kwargs: dict[str, Any] = {}
        if json_mode:
            model_kwargs["response_format"] = {"type": "json_object"}

        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=float(self.settings.forgeai_llm_timeout),
            model_kwargs=model_kwargs,
        )

    def _discover_groq_model(self, api_key: str, base_url: str) -> Optional[str]:
        """Fetch an active chat model from Groq /models if the configured one is 404."""
        try:
            with httpx.Client(timeout=8.0) as client:
                r = client.get(
                    f"{base_url.rstrip('/')}/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                r.raise_for_status()
                models = [
                    m.get("id", "")
                    for m in r.json().get("data", [])
                    if isinstance(m, dict)
                    and m.get("active", True)
                    and not any(x in m.get("id", "").lower() for x in ("whisper", "guard", "tts", "playai"))
                ]
                for preferred in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "qwen/qwen3-32b"):
                    if preferred in models:
                        return preferred
                return models[0] if models else None
        except Exception:
            return None

    def _invoke_provider(
        self,
        provider: str,
        lc_messages: list[BaseMessage],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        retries: int,
    ) -> str:
        last_err: Optional[Exception] = None
        use_json_mode = json_mode
        effective_max_tokens = max(max_tokens, 1200) if json_mode else max_tokens

        for attempt in range(retries + 1):
            try:
                t0 = time.perf_counter()
                model = self._build_chat_model(provider, temperature, effective_max_tokens, use_json_mode)
                resp = model.invoke(lc_messages)
                self._record_usage(resp, (time.perf_counter() - t0) * 1000.0)
                content = resp.content
                if isinstance(content, list):
                    content = " ".join(str(part) for part in content)
                text = str(content).strip()
                if not text:
                    raise LLMError(f"Empty response from provider '{provider}' (length limit or filter).")
                if json_mode:
                    # Validate JSON before accepting so truncated/invalid JSON triggers retry or fallback
                    extract_json(text)
                return text
            except LLMNotConfiguredError:
                raise
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if provider.lower() == "groq" and ("404" in err_str or "model_not_found" in err_str):
                    discovered = self._discover_groq_model(
                        self.settings.groq_api_key.strip(),
                        self.settings.groq_base_url,
                    )
                    if discovered and discovered != self.settings.groq_model:
                        logger.info("Auto-switching Groq model from '%s' to '%s'.", self.settings.groq_model, discovered)
                        self.settings.groq_model = discovered
                        continue
                # Transient 503 / 429 / overloaded errors -> retry with exponential backoff
                is_transient = any(
                    k in err_str.lower()
                    for k in ("503", "unavailable", "overloaded", "429", "rate limit", "timeout")
                )
                if is_transient and attempt < retries:
                    delay = min(8.0, 1.0 * (2 ** attempt))
                    logger.warning(
                        "Provider '%s' transient error (%s); retrying in %.1fs (attempt %d/%d).",
                        provider,
                        err_str[:120],
                        delay,
                        attempt + 1,
                        retries + 1,
                    )
                    time.sleep(delay)
                    continue

                # If strict json_object validation or length limit failed, retry without response_format and more tokens
                if use_json_mode and any(
                    k in err_str.lower()
                    for k in ("json_validate_failed", "json", "length", "max_tokens", "could not parse")
                ):
                    logger.warning(
                        "Provider '%s' JSON/length issue on attempt %d (%s); retrying without strict json_object.",
                        provider,
                        attempt + 1,
                        err_str[:160],
                    )
                    use_json_mode = False
                    effective_max_tokens = max(effective_max_tokens, 2048)
                else:
                    logger.warning("Provider '%s' attempt %d failed: %s", provider, attempt + 1, exc)
                if attempt < retries:
                    time.sleep(min(6.0, 0.8 * (2 ** attempt)))
        raise LLMError(f"Provider '{provider}' failed: {last_err}")

    def chat_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
        temperature: float = 0.0,
        max_tokens: int = 1000,
        retries: int = 2,
    ) -> dict[str, Any]:
        """Invoke LLM with native tool calling (tool_choice='auto') and primary->fallback failover."""
        self.refresh_settings()
        lc_messages = _to_lc_messages(messages)
        primary = self.settings.forgeai_llm_provider.lower()
        fallback = self.settings.forgeai_fallback_provider.lower()

        providers = [primary]
        if fallback and fallback not in {"none", primary}:
            providers.append(fallback)

        errors: list[str] = []
        for idx, prov in enumerate(providers):
            last_err: Optional[Exception] = None
            for attempt in range(retries + 1):
                try:
                    t0 = time.perf_counter()
                    base_model = self._build_chat_model(prov, temperature, max_tokens, json_mode=False)
                    bound = base_model.bind_tools(tools, tool_choice=tool_choice)
                    resp = bound.invoke(lc_messages)
                    self._record_usage(resp, (time.perf_counter() - t0) * 1000.0)
                    raw_tcs = getattr(resp, "tool_calls", None) or []
                    parsed_tcs = [
                        {
                            "name": tc.get("name", ""),
                            "arguments": tc.get("args", {}) if isinstance(tc.get("args"), dict) else {},
                        }
                        for tc in raw_tcs
                        if isinstance(tc, dict) and tc.get("name")
                    ]
                    content = resp.content
                    if isinstance(content, list):
                        content = " ".join(str(p) for p in content)
                    return {"content": str(content or "").strip(), "tool_calls": parsed_tcs}
                except LLMNotConfiguredError:
                    raise
                except Exception as exc:
                    last_err = exc
                    err_str = str(exc)
                    if prov.lower() == "groq" and ("404" in err_str or "model_not_found" in err_str):
                        discovered = self._discover_groq_model(
                            self.settings.groq_api_key.strip(),
                            self.settings.groq_base_url,
                        )
                        if discovered and discovered != self.settings.groq_model:
                            self.settings.groq_model = discovered
                            continue
                    if attempt < retries and any(
                        k in err_str.lower() for k in ("503", "unavailable", "overloaded", "429", "rate limit", "timeout")
                    ):
                        time.sleep(min(8.0, 1.0 * (2 ** attempt)))
                        continue
                    break
            errors.append(f"{prov}: {last_err}")
            if idx < len(providers) - 1:
                logger.warning("Tool-calling primary '%s' failed; falling back to '%s'.", prov, providers[idx + 1])

        raise LLMError(f"All providers failed tool calling: {' | '.join(errors)}")

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1800,
        json_mode: bool = False,
        retries: int = 2,
    ) -> str:
        self.refresh_settings()
        lc_messages = _to_lc_messages(messages)
        primary = self.settings.forgeai_llm_provider.lower()
        fallback = self.settings.forgeai_fallback_provider.lower()

        providers = [primary]
        if fallback and fallback not in {"none", primary}:
            providers.append(fallback)

        errors: list[str] = []
        for idx, prov in enumerate(providers):
            try:
                return self._invoke_provider(prov, lc_messages, temperature, max_tokens, json_mode, retries)
            except Exception as exc:
                errors.append(f"{prov}: {exc}")
                if idx < len(providers) - 1:
                    logger.warning("Primary LLM '%s' failed; falling back to '%s'.", prov, providers[idx + 1])

        if all("API key missing" in e or "not configured" in e.lower() for e in errors):
            raise LLMNotConfiguredError(" | ".join(errors))
        raise LLMError(f"All configured LLM providers failed: {' | '.join(errors)}")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ) -> Any:
        raw = self.chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        return extract_json(raw)


def extract_json(text: str) -> Any:
    """Robustly parse JSON from an LLM response, stripping markdown fences or reasoning tags."""
    cleaned = text.strip()
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if match:
        return json.loads(match.group(1))
    raise ValueError(f"Could not parse JSON from LLM output: {text[:300]}")


_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client

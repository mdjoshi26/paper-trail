from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass

from openai import AsyncOpenAI

from app.config import Settings
from app.models import ProviderName


class ProviderError(RuntimeError):
    pass


@dataclass(slots=True)
class UsageRecord:
    provider: ProviderName
    model: str
    input_tokens: int
    output_tokens: int


# Opt-in usage ledger: evaluation scripts set a list here and every generate() call made in
# that context (including graph worker tasks, which inherit it) appends the provider-reported
# token counts. The web app never sets it, so requests do not share or accumulate state.
usage_ledger: ContextVar[list[UsageRecord] | None] = ContextVar("usage_ledger", default=None)


def _record_usage(provider: ProviderName, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
    ledger = usage_ledger.get()
    if ledger is not None:
        ledger.append(UsageRecord(provider, model, input_tokens or 0, output_tokens or 0))


class LLMGateway:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._openai = (
            AsyncOpenAI(api_key=settings.openai_api_key)
            if settings.openai_api_key
            else None
        )
        self._nvidia = (
            AsyncOpenAI(
                api_key=settings.nvidia_api_key,
                base_url=settings.nvidia_base_url,
            )
            if settings.nvidia_api_key
            else None
        )

    async def generate(
        self,
        provider: ProviderName,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int = 1_200,
        reasoning_effort: str | None = None,
    ) -> str:
        if self.settings.effective_demo_mode:
            return self._demo_response(system_prompt, user_prompt, provider, model)

        try:
            if provider == "openai":
                if not self._openai:
                    raise ProviderError("OPENAI_API_KEY is not configured")
                response = await self._openai.responses.create(
                    model=model,
                    instructions=system_prompt,
                    input=user_prompt,
                    max_output_tokens=max_output_tokens,
                    reasoning={"effort": reasoning_effort or self.settings.final_reasoning_effort},
                    store=False,
                )
                usage = response.usage
                _record_usage(provider, model, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))
                return response.output_text.strip()

            if not self._nvidia:
                raise ProviderError("NVIDIA_API_KEY is not configured")
            response = await self._nvidia.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_output_tokens,
                temperature=0.2,
                top_p=0.95,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            usage = response.usage
            _record_usage(provider, model, getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:  # provider SDK exceptions vary by release
            raise ProviderError(f"{provider} generation failed: {exc}") from exc

    async def stream(
        self,
        provider: ProviderName,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> AsyncIterator[str]:
        if self.settings.effective_demo_mode:
            text = self._demo_response(system_prompt, user_prompt, provider, model)
            for token in text.split(" "):
                yield token + " "
                await asyncio.sleep(0)
            return

        try:
            if provider == "openai":
                if not self._openai:
                    raise ProviderError("OPENAI_API_KEY is not configured")
                stream = await self._openai.responses.create(
                    model=model,
                    instructions=system_prompt,
                    input=user_prompt,
                    reasoning={"effort": self.settings.final_reasoning_effort},
                    store=False,
                    stream=True,
                )
                async for event in stream:
                    if event.type == "response.output_text.delta":
                        yield event.delta
                return

            if not self._nvidia:
                raise ProviderError("NVIDIA_API_KEY is not configured")
            stream = await self._nvidia.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                top_p=0.95,
                max_tokens=2_000,
                stream=True,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as exc:
            raise ProviderError(f"{provider} streaming failed: {exc}") from exc

    @staticmethod
    def _demo_response(
        system_prompt: str,
        user_prompt: str,
        provider: ProviderName,
        model: str,
    ) -> str:
        context = user_prompt[-1_800:].strip()
        return (
            f"Demo response generated through the {provider} route ({model}). "
            "The production answer will use the supplied evidence and preserve citations.\n\n"
            f"Context preview:\n{context}"
        )

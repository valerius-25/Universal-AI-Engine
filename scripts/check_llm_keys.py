"""Check each configured LLM provider in `.env` individually (Primary, Backup #1, Backup #2, Local Ollama).

Run:
    .venv/bin/python -m scripts.check_llm_keys
"""

from __future__ import annotations

import asyncio

from app.config import Settings
from app.llm.providers import LLMRequest, OllamaProvider, OpenAICompatibleProvider


async def _check_one(label: str, provider, model: str, is_configured: bool = True) -> None:
    if not is_configured:
        print(f"[SKIP] {label}: API key not set in .env")
        return
    req = LLMRequest(
        messages=[
            {"role": "system", "content": "Reply briefly in Armenian (հայերեն)."},
            {"role": "user", "content": "Բարև, պատասխանիր մեկ նախադասությամբ՝ աշխատո՞ւմ ես։"},
        ],
        model=model,
        max_tokens=200,
        timeout_seconds=18.0,
    )
    try:
        resp = await provider.generate(req)
        preview = resp.content.replace("\n", " ")[:120]
        print(
            f"[OK]   {label} | model={resp.model_name} | {resp.execution_time_ms}ms | "
            f"tokens={resp.total_tokens} | reply: {preview}"
        )
    except Exception as exc:
        print(f"[FAIL] {label} | model={model} | error: {exc}")


async def main() -> None:
    settings = Settings()
    print("=== Checking .env LLM providers individually (Armenian test prompt) ===\n")

    primary = OpenAICompatibleProvider(
        settings,
        name="openai_compatible",
        base_url=settings.cloud_llm_base_url,
        api_key=settings.cloud_llm_api_key,
        default_model=settings.cloud_llm_default_model,
    )
    backup1 = OpenAICompatibleProvider(
        settings,
        name="cloud_backup_1",
        base_url=settings.backup_llm_1_base_url,
        api_key=settings.backup_llm_1_api_key,
        default_model=settings.backup_llm_1_model,
    )
    backup2 = OpenAICompatibleProvider(
        settings,
        name="cloud_backup_2",
        base_url=settings.backup_llm_2_base_url,
        api_key=settings.backup_llm_2_api_key,
        default_model=settings.backup_llm_2_model,
    )
    ollama = OllamaProvider(settings)

    await _check_one("1. Primary Cloud", primary, settings.cloud_llm_default_model, primary.is_configured)
    await _check_one("2. Backup Cloud #1", backup1, settings.backup_llm_1_model, backup1.is_configured)
    await _check_one("3. Backup Cloud #2", backup2, settings.backup_llm_2_model, backup2.is_configured)
    await _check_one("4. Local Ollama", ollama, settings.ollama_default_model, True)


if __name__ == "__main__":
    asyncio.run(main())

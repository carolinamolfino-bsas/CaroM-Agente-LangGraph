"""Configuración del agente (validada con Pydantic y leída del .env). Repo autocontenido."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class MissingAPIKeyError(ValueError):
    """Falta la API key del proveedor elegido."""


class Proveedor(StrEnum):
    OLLAMA = "ollama"        # local y gratis (default)
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


MODELOS_POR_DEFECTO = {
    Proveedor.OLLAMA: "qwen2.5:7b",   # soporta tool calling
    Proveedor.OPENAI: "gpt-4o-mini",
    Proveedor.ANTHROPIC: "claude-haiku-4-5",
}
_KEY_ENV = {Proveedor.OPENAI: "OPENAI_API_KEY", Proveedor.ANTHROPIC: "ANTHROPIC_API_KEY"}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    proveedor: Proveedor = Proveedor.OLLAMA
    modelo: str = Field(min_length=1)
    temperatura: float = Field(default=0.0, ge=0, le=1)
    api_key: SecretStr | None = None
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = Field(default=8192, ge=2048, le=131072,
                                description="Contexto de Ollama (el default de 2048 se queda corto)")
    db_path: Path = Path("data/tienda.db")
    checkpoints_path: Path = Path("data/checkpoints.sqlite")
    # Consigna: techo de pasos para evitar bucles infinitos (y costos inesperados).
    recursion_limit: int = Field(default=10, ge=4, le=50)
    # "Estado sucio": máximo de tokens del historial que se envía al modelo.
    max_tokens_historial: int = Field(default=3000, ge=500, le=100_000)

    def require_api_key(self) -> str | None:
        if self.proveedor is Proveedor.OLLAMA:
            return None
        if self.api_key is None:
            raise MissingAPIKeyError(
                f"Falta {_KEY_ENV[self.proveedor]} para LLM_PROVIDER={self.proveedor}. "
                "Cargala en el .env o usá LLM_PROVIDER=ollama (local y gratis)."
            )
        return self.api_key.get_secret_value()

    @classmethod
    def from_env(cls) -> Settings:
        proveedor = Proveedor((os.getenv("LLM_PROVIDER") or "ollama").lower())
        key = os.getenv(_KEY_ENV[proveedor]) if proveedor in _KEY_ENV else None
        data: dict = {
            "proveedor": proveedor,
            "modelo": os.getenv("LLM_MODEL") or MODELOS_POR_DEFECTO[proveedor],
            "api_key": SecretStr(key) if key else None,
        }
        for env, campo in (
            ("LLM_TEMPERATURE", "temperatura"),
            ("OLLAMA_URL", "ollama_url"),
            ("OLLAMA_NUM_CTX", "ollama_num_ctx"),
            ("DB_PATH", "db_path"),
            ("CHECKPOINTS_PATH", "checkpoints_path"),
            ("RECURSION_LIMIT", "recursion_limit"),
            ("MAX_TOKENS_HISTORIAL", "max_tokens_historial"),
        ):
            if (valor := os.getenv(env)) not in (None, ""):
                data[campo] = valor
        return cls(**data)


def build_llm(settings: Settings) -> BaseChatModel:
    """Crea el chat model (todavía sin herramientas: se vinculan con bind_tools en el grafo)."""
    key = settings.require_api_key()
    if settings.proveedor is Proveedor.OLLAMA:
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.modelo, temperature=settings.temperatura,
                          base_url=settings.ollama_url, num_ctx=settings.ollama_num_ctx)
    if settings.proveedor is Proveedor.OPENAI:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.modelo, temperature=settings.temperatura,
                          api_key=SecretStr(key or ""))
    from langchain_anthropic import ChatAnthropic

    # La API de Anthropic (2026-10-21) ya no acepta temperature: se usa la del modelo.
    return ChatAnthropic(model_name=settings.modelo, api_key=SecretStr(key or ""),
                         timeout=None, stop=None)

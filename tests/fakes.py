"""Modelo de chat falso con tool calling, para probar el grafo sin red ni API keys."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


def llamar(herramienta: str, **args: Any) -> AIMessage:
    """Respuesta del modelo que pide UNA herramienta."""
    return AIMessage(content="", tool_calls=[
        {"name": herramienta, "args": args, "id": f"call_{herramienta}_{abs(hash(str(args))) % 10_000}"}])


def responder(texto: str) -> AIMessage:
    return AIMessage(content=texto)


class FakeToolModel(BaseChatModel):
    """Devuelve las respuestas del guion en orden y registra lo que recibe en cada llamada.

    Cada elemento del guion es un AIMessage, o una función que recibe los mensajes
    y devuelve un AIMessage (para respuestas que dependen del contexto).
    """

    guion: list[Any]
    registro: dict = Field(default_factory=lambda: {"llamadas": 0, "mensajes": [], "tools": []})

    @property
    def _llm_type(self) -> str:
        return "fake-tool-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeToolModel:
        self.registro["tools"] = [getattr(t, "name", str(t)) for t in tools]
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kw: Any) -> ChatResult:
        i = self.registro["llamadas"]
        self.registro["llamadas"] += 1
        self.registro["mensajes"].append(list(messages))
        paso = self.guion[min(i, len(self.guion) - 1)]
        mensaje: AIMessage = paso(messages) if isinstance(paso, Callable) else paso  # type: ignore[arg-type]
        if isinstance(mensaje, Exception):
            raise mensaje
        return ChatResult(generations=[ChatGeneration(message=mensaje.model_copy(deep=True))])

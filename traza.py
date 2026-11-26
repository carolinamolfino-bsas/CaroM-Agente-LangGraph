"""Traza ReAct de un turno: Pensamiento → Acción → Observación → ... → Respuesta.

Se arma a partir de los mensajes que el grafo agregó al estado durante el turno,
y se exporta como JSON (estructurado) y como log de texto (legible, con el
mismo formato que el ejemplo de la consigna).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel, Field


class Paso(BaseModel):
    tipo: Literal["pensamiento", "accion", "observacion"]
    herramienta: str | None = None
    argumentos: dict[str, Any] | None = None
    contenido: Any = None
    error: bool = False


class Turno(BaseModel):
    thread_id: str
    pregunta: str
    pasos: list[Paso] = Field(default_factory=list)
    respuesta: str
    llamadas_herramientas: int
    errores_herramientas: int
    llamadas_llm: int
    aviso: str | None = None
    duracion_s: float

    def herramientas_usadas(self) -> list[str]:
        return [p.herramienta or "" for p in self.pasos if p.tipo == "accion"]


def _texto(contenido: Any) -> str:
    if isinstance(contenido, str):
        return contenido
    if isinstance(contenido, list):  # algunos proveedores devuelven bloques
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in contenido)
    return str(contenido)


def _parsear(contenido: Any) -> Any:
    texto = _texto(contenido)
    try:
        return json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return texto


def construir_turno(thread_id: str, pregunta: str, nuevos: Sequence[BaseMessage],
                    *, aviso: str | None, duracion_s: float) -> Turno:
    pasos: list[Paso] = []
    respuesta = ""
    for m in nuevos:
        if isinstance(m, AIMessage):
            texto = _texto(m.content).strip()
            if m.tool_calls:
                if texto:
                    pasos.append(Paso(tipo="pensamiento", contenido=texto))
                pasos.extend(Paso(tipo="accion", herramienta=tc["name"], argumentos=tc["args"])
                             for tc in m.tool_calls)
            else:
                respuesta = texto
        elif isinstance(m, ToolMessage):
            pasos.append(Paso(tipo="observacion", herramienta=m.name,
                              contenido=_parsear(m.content), error=m.status == "error"))
    return Turno(
        thread_id=thread_id, pregunta=pregunta, pasos=pasos,
        respuesta=respuesta or (aviso or ""),
        llamadas_herramientas=sum(p.tipo == "accion" for p in pasos),
        errores_herramientas=sum(p.error for p in pasos),
        llamadas_llm=sum(isinstance(m, AIMessage) for m in nuevos),
        aviso=aviso, duracion_s=round(duracion_s, 2),
    )


def _args(argumentos: dict[str, Any] | None) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (argumentos or {}).items())


def a_log(turno: Turno) -> str:
    """Formato del ejemplo de la consigna."""
    lineas = [f'[thread_id={turno.thread_id}]', f'Usuario: "{turno.pregunta}"']
    for p in turno.pasos:
        if p.tipo == "pensamiento":
            lineas.append(f"→ El agente razona: {p.contenido}")
        elif p.tipo == "accion":
            lineas.append(f"→ El agente decide usar la herramienta: {p.herramienta}({_args(p.argumentos)})")
        else:
            prefijo = "→ La herramienta devuelve un ERROR" if p.error else "→ La herramienta devuelve"
            lineas.append(f"{prefijo}: {json.dumps(p.contenido, ensure_ascii=False)}")
    if turno.aviso:
        lineas.append(f"→ AVISO: {turno.aviso}")
    else:
        lineas.append("→ El agente razona: ya tiene los datos → responde."
                      if turno.llamadas_herramientas else "→ El agente responde sin usar herramientas.")
    lineas.append(f'Respuesta: "{turno.respuesta}"')
    lineas.append(f"({turno.llamadas_herramientas} llamadas a herramientas, "
                  f"{turno.llamadas_llm} llamadas al modelo, {turno.duracion_s} s)")
    return "\n".join(lineas)

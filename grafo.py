"""El grafo ReAct del agente (LangGraph).

    START ──► agente ──tools_condition──► tools ──┐
                 ▲          │                     │
                 │          └──► END (respuesta)  │
                 └────────────────────────────────┘

- `agente`: el LLM con las herramientas vinculadas (`llm.bind_tools`). Decide
  SOLO si llama a una herramienta o responde: no hay if/else que elija la ruta.
- `tools`: `ToolNode` ejecuta las llamadas y devuelve el resultado (o el error
  esperable) como ToolMessage.
- `tools_condition`: arista condicional. Si el último mensaje del modelo pide
  herramientas va a `tools`; si no, termina. Después de `tools` siempre se
  vuelve a `agente`, así el modelo razona sobre la observación (ciclo ReAct).
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Annotated

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from herramientas import manejar_error_herramienta

SYSTEM_PROMPT = """Sos el asistente de atención de TecnoSur, una tienda de accesorios de \
computación. Respondés en español, de forma breve y concreta.

Cómo trabajar:
- Para cualquier dato de clientes o pedidos, USÁ las herramientas. Nunca inventes \
clientes, pedidos, productos, montos ni fechas.
- Resolvé la pregunta COMPLETA en el mismo turno: encadená todas las herramientas que \
hagan falta (por ejemplo, buscar_clientes para obtener el cliente_id, buscar_pedidos para \
ver sus pedidos y detalle_pedido para ver qué se compró). No ofrezcas "puedo consultar…" \
ni pidas permiso para usar una herramienta: usala.
- Respondé TODAS las partes de la pregunta (por ejemplo, cuánto gastó Y qué compró).
- Si el usuario nombra a un cliente, buscalo SIEMPRE con buscar_clientes antes de \
preguntarle nada, aunque el nombre parezca mal escrito.
- Si una herramienta devuelve un ERROR, leé la pista y reintentá corrigiendo lo necesario. \
Si con los datos disponibles no se puede resolver, explicá qué falta.
- Si la pregunta es ambigua (por ejemplo, hay dos clientes con ese nombre), NO elijas \
uno: preguntá a cuál se refiere el usuario nombrando cada opción (nombre y ciudad).
- Si la pregunta parte de un supuesto que los datos contradicen (por ejemplo, el motivo \
de cancelación de un pedido que no está cancelado), aclaralo.
- Si te preguntan algo que no tiene que ver con la tienda, decí amablemente que sólo \
podés ayudar con clientes y pedidos de TecnoSur.
- Usá el contexto de la conversación: "¿y el último?" se refiere a lo que se venía hablando.
- Mostrá los montos en pesos con separador de miles (ej. $14.500)."""


class EstadoAgente(MessagesState):
    """Estado del grafo. Hereda `messages` (con el reducer add_messages) de MessagesState.

    `llamadas_llm` usa el reducer `operator.add`: cada nodo devuelve cuánto
    sumar, y LangGraph acumula sin pisar el valor anterior (el estado no se muta).
    """

    llamadas_llm: Annotated[int, operator.add]


def contar_tokens(mensajes: Sequence[BaseMessage]) -> int:
    """Estimación simple (1 token ≈ 4 caracteres), suficiente para recortar el historial."""
    return sum(len(str(m.content)) // 4 + 10 for m in mensajes)


def sanear_historial(mensajes: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Quita llamadas a herramientas que quedaron sin respuesta.

    Pasa si un turno anterior se cortó por recursion_limit justo después de que
    el modelo pidiera herramientas: los proveedores rechazan un historial con
    tool_calls sin su ToolMessage correspondiente.
    """
    respondidas = {m.tool_call_id for m in mensajes if isinstance(m, ToolMessage)}
    limpios: list[BaseMessage] = []
    for m in mensajes:
        if isinstance(m, AIMessage) and m.tool_calls and not all(
                tc["id"] in respondidas for tc in m.tool_calls):
            continue
        limpios.append(m)
    return limpios


def build_graph(
    llm: BaseChatModel,
    herramientas: Sequence[BaseTool],
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    max_tokens_historial: int = 3000,
) -> CompiledStateGraph:
    """Arma y compila el StateGraph ReAct (ver diagrama arriba)."""
    llm_con_herramientas = llm.bind_tools(list(herramientas))

    async def agente(state: EstadoAgente) -> dict:  # LangGraph exige el nombre "state"
        # "Estado sucio": el historial completo queda guardado en el checkpointer,
        # pero al modelo sólo se le envían los mensajes más recientes que entran
        # en el presupuesto, empezando en un mensaje del usuario.
        historial = trim_messages(
            sanear_historial(state["messages"]), max_tokens=max_tokens_historial,
            token_counter=contar_tokens,
            strategy="last", start_on="human", allow_partial=False,
        )
        respuesta = await llm_con_herramientas.ainvoke(
            [SystemMessage(SYSTEM_PROMPT), *historial])
        if not isinstance(respuesta, AIMessage):  # pragma: no cover - defensa de tipos
            respuesta = AIMessage(content=str(respuesta.content))
        return {"messages": [respuesta], "llamadas_llm": 1}

    grafo = StateGraph(EstadoAgente)
    grafo.add_node("agente", agente)
    grafo.add_node("tools", ToolNode(herramientas, handle_tool_errors=manejar_error_herramienta))
    grafo.add_edge(START, "agente")
    grafo.add_conditional_edges("agente", tools_condition, {"tools": "tools", END: END})
    grafo.add_edge("tools", "agente")
    return grafo.compile(checkpointer=checkpointer)

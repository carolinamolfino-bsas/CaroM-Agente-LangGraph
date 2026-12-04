"""Herramientas del agente (contrato con el LLM).

El modelo elige qué herramienta usar leyendo SOLO el nombre, el docstring y la
descripción de cada argumento. Por eso los docstrings dicen cuándo usarla,
qué devuelve y qué hacer si falla.

Errores (regla de excepciones acotadas):
- `HerramientaError`: error ESPERABLE (cliente inexistente, búsqueda sin
  resultados...). El ToolNode lo devuelve al modelo como ToolMessage de error,
  con una pista, para que reintente o pida una aclaración.
- `ToolInvocationError`: el modelo pasó argumentos inválidos. También vuelve al
  modelo para que los corrija.
- Cualquier otro error (un bug) NO se captura: se ve con su traceback.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import BaseTool, ToolException, tool
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import BaseModel, Field

from tienda import TiendaDB, normalizar, pesos


class HerramientaError(ToolException):
    """Error esperable de una herramienta; el mensaje le dice al modelo cómo seguir."""


def manejar_error_herramienta(e: ToolException) -> str:
    """Convierte SOLO errores esperables en un ToolMessage para el modelo.

    LangGraph infiere de la anotación (`ToolException`) qué tipos maneja:
    `HerramientaError` y `ToolInvocationError` heredan de ella; cualquier otra
    excepción se propaga (no se ocultan bugs).
    """
    if isinstance(e, ToolInvocationError):
        return f"ERROR: argumentos inválidos para '{e.tool_name}': {e.message}. Corregilos y reintentá."
    return f"ERROR: {e}"


class BuscarClientesArgs(BaseModel):
    nombre: str = Field(
        min_length=2,
        description="Nombre, apellido o parte del nombre del cliente (ej. 'Pérez', 'maria'). "
                    "No hace falta respetar mayúsculas ni tildes.",
    )


class BuscarPedidosArgs(BaseModel):
    cliente_id: int = Field(gt=0, description="Id numérico del cliente (ej. 102).")
    estado: Literal["pendiente", "enviado", "entregado", "cancelado"] | None = Field(
        default=None, description="Filtrar por estado. Omitir para traer todos.")


class DetallePedidoArgs(BaseModel):
    pedido_id: int = Field(gt=0, description="Id numérico del pedido (ej. 1006).")


def crear_herramientas(db: TiendaDB) -> list[BaseTool]:
    """Crea las herramientas ligadas a una base concreta (facilita los tests)."""

    @tool(args_schema=BuscarClientesArgs)
    async def buscar_clientes(nombre: str) -> list[dict[str, Any]]:
        """Busca clientes de la tienda TecnoSur por nombre o apellido y devuelve su cliente_id.

        Usala SIEMPRE que el usuario mencione a un cliente por su nombre, ANTES de
        preguntarle nada, aunque el nombre parezca mal escrito: la búsqueda ignora
        mayúsculas y tildes. Devuelve una lista de coincidencias con cliente_id, nombre
        y ciudad.
        - Si devuelve VARIOS clientes y no queda claro a cuál se refiere el usuario,
          NO elijas uno: preguntale a cuál se refiere, mencionando cada opción con su
          nombre y ciudad.
        - Si no encuentra a nadie, devuelve un error: reintentá con sólo el apellido o
          sólo el nombre (puede haber errores de tipeo).
        """
        consulta = normalizar(nombre).split()
        coincidencias = [
            c for c in await db.clientes()
            if all(palabra in normalizar(c["nombre"]) for palabra in consulta)
        ]
        if not coincidencias:
            raise HerramientaError(
                f"No hay clientes que coincidan con '{nombre}'. Reintentá con una parte del "
                "nombre (por ejemplo sólo el apellido o sólo el nombre de pila)."
            )
        return coincidencias

    @tool(args_schema=BuscarPedidosArgs)
    async def buscar_pedidos(cliente_id: int, estado: str | None = None) -> dict[str, Any]:
        """Devuelve los pedidos de un cliente (por cliente_id): cantidad, total facturado y lista.

        Usala para preguntas sobre cuántos pedidos hizo un cliente, cuánto gastó o cuál
        fue su último pedido. Necesita el cliente_id numérico: si sólo tenés el nombre,
        usá antes `buscar_clientes`.
        Devuelve: cliente, cantidad_pedidos (sin cancelados), total_facturado (suma de los
        pedidos no cancelados, en pesos), cancelados, y la lista de pedidos ordenada por
        fecha (el último de la lista es el más reciente) con pedido_id, fecha, estado y total.
        Para saber qué se compró en un pedido, llamá a `detalle_pedido` con su pedido_id
        en el mismo turno (no le preguntes al usuario si quiere verlo).
        """
        cliente = await db.cliente(cliente_id)
        if cliente is None:
            raise HerramientaError(
                f"No existe el cliente {cliente_id}. Si conocés el nombre, usá buscar_clientes "
                "para obtener el cliente_id correcto; si no, pedile el dato al usuario."
            )
        pedidos = await db.pedidos_de(cliente_id)
        if estado:
            pedidos = [p for p in pedidos if p["estado"] == estado]
        validos = [p for p in pedidos if p["estado"] != "cancelado"]
        total = sum(int(p["total"]) for p in validos)
        return {
            "cliente": cliente,
            "cantidad_pedidos": len(validos),
            "total_facturado": total,
            "total_formateado": pesos(total),
            "cancelados": len(pedidos) - len(validos),
            "pedidos": pedidos,
        }

    @tool(args_schema=DetallePedidoArgs)
    async def detalle_pedido(pedido_id: int) -> dict[str, Any]:
        """Devuelve el detalle de UN pedido: productos, cantidades, precios, total y estado.

        Usala cuando el usuario pregunte qué se compró en un pedido, cuánto costó, en qué
        estado está o por qué se canceló. Si el pedido está cancelado, incluye
        motivo_cancelacion; si NO está cancelado, ese campo es null (no inventes un motivo).
        Necesita el pedido_id: obtenelo con `buscar_pedidos` si no lo tenés.
        """
        pedido = await db.pedido(pedido_id)
        if pedido is None:
            raise HerramientaError(
                f"No existe el pedido {pedido_id}. Usá buscar_pedidos para ver los pedidos "
                "reales del cliente."
            )
        total = sum(int(i["subtotal"]) for i in pedido["items"])
        return {**pedido, "total": total, "total_formateado": pesos(total)}

    return [buscar_clientes, buscar_pedidos, detalle_pedido]

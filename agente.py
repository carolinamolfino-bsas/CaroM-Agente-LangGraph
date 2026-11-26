"""Agente ReAct con memoria persistente (AsyncSqliteSaver + thread_id).

Uso desde la terminal (cada comando es un proceso nuevo: la memoria sale del SQLite):

    python agente.py "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" --thread demo
    python agente.py "¿Y el último?" --thread demo          # recuerda la conversación
    python agente.py --historial --thread demo             # muestra lo guardado
    python agente.py --olvidar --thread demo               # borra ese hilo

Desde código:

    async with Agente.abrir(Settings.from_env()) as agente:
        turno = await agente.preguntar("¿...?", thread_id="demo")
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from config import MissingAPIKeyError, Settings, build_llm
from errores import ERRORES_DE_SERVICIO, ServicioError
from grafo import build_graph
from herramientas import crear_herramientas
from tienda import TiendaDB
from traza import Turno, a_log, construir_turno

logger = logging.getLogger("agente")


class Agente:
    """Envuelve el grafo compilado con su checkpointer y el límite de pasos."""

    def __init__(self, grafo: CompiledStateGraph, checkpointer: AsyncSqliteSaver,
                 settings: Settings) -> None:
        self.grafo = grafo
        self.checkpointer = checkpointer
        self.settings = settings

    @classmethod
    @asynccontextmanager
    async def abrir(cls, settings: Settings, *,
                    llm: BaseChatModel | None = None) -> AsyncIterator[Agente]:
        """Prepara la base de la tienda, abre el checkpointer SQLite y compila el grafo."""
        db = TiendaDB(settings.db_path)
        await db.inicializar()
        settings.checkpoints_path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoints_path)) as saver:
            await saver.setup()  # crea las tablas la primera vez
            grafo = build_graph(llm or build_llm(settings), crear_herramientas(db),
                                checkpointer=saver,
                                max_tokens_historial=settings.max_tokens_historial)
            yield cls(grafo, saver, settings)

    def _config(self, thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id},
                "recursion_limit": self.settings.recursion_limit}

    async def historial(self, thread_id: str) -> list[BaseMessage]:
        estado = await self.grafo.aget_state(self._config(thread_id))
        return list(estado.values.get("messages", [])) if estado.values else []

    async def olvidar(self, thread_id: str) -> None:
        await self.checkpointer.adelete_thread(thread_id)

    async def preguntar(self, pregunta: str, *, thread_id: str) -> Turno:
        """Un turno de conversación. El grafo decide solo si usa herramientas y cuántas veces."""
        if not pregunta.strip():
            raise ValueError("La pregunta está vacía")
        config = self._config(thread_id)
        previos = len(await self.historial(thread_id))
        inicio = time.perf_counter()
        aviso = None
        try:
            await self.grafo.ainvoke({"messages": [HumanMessage(pregunta)]}, config)
        except GraphRecursionError:
            # Techo de pasos alcanzado: se corta el ciclo en vez de gastar sin límite.
            aviso = (f"Se alcanzó el límite de {self.settings.recursion_limit} pasos sin llegar "
                     "a una respuesta. Probá con una pregunta más concreta.")
            logger.warning(aviso)
        except ERRORES_DE_SERVICIO as exc:  # sólo errores del proveedor / red
            raise ServicioError(exc) from exc
        nuevos = (await self.historial(thread_id))[previos:]
        return construir_turno(thread_id, pregunta, nuevos, aviso=aviso,
                               duracion_s=time.perf_counter() - inicio)


async def _cli() -> int:
    parser = argparse.ArgumentParser(description="Agente ReAct con memoria persistente")
    parser.add_argument("pregunta", nargs="?")
    parser.add_argument("--thread", default="cli", help="thread_id de la conversación")
    parser.add_argument("--historial", action="store_true", help="Mostrar lo guardado del hilo")
    parser.add_argument("--olvidar", action="store_true", help="Borrar el hilo")
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
        async with Agente.abrir(settings) as agente:
            if args.olvidar:
                await agente.olvidar(args.thread)
                print(f"Hilo '{args.thread}' borrado.")
                return 0
            if args.historial or not args.pregunta:
                for m in await agente.historial(args.thread):
                    print(f"[{m.type}] {str(m.content)[:200]}")
                return 0
            turno = await agente.preguntar(args.pregunta, thread_id=args.thread)
    except (ValidationError, MissingAPIKeyError, ServicioError) as exc:
        print(f"No se pudo ejecutar el agente: {exc}")
        if isinstance(exc, ServicioError) and settings.proveedor.value == "ollama":
            print("¿Está abierto Ollama y descargaste el modelo? (ver README)")
        return 2
    print(a_log(turno))
    return 0


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    for ruidoso in ("httpx", "httpcore", "aiosqlite"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    sys.exit(asyncio.run(_cli()))

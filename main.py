"""Escenarios de prueba del agente, con verificación automática y traza ReAct.

    python main.py                                   # corre los escenarios
    python main.py --guardar ejemplos/traza_react    # además guarda .json y .log

Escenarios (cada uno en su propio thread_id):
1. Memoria: el ejemplo de la consigna ("cliente 102" y después "¿y el último?").
   El segundo turno se hace con un agente NUEVO, que recupera la conversación
   desde el archivo SQLite: la memoria no vive en la RAM del proceso.
2. Multi-paso: la respuesta exige encadenar 2 o más herramientas.
3. Ciclo de retorno: nombre con error de tipeo → la búsqueda falla → reintenta.
4. Cliente inexistente: la herramienta devuelve error → no inventa datos.
5. Ambigüedad: dos clientes "García" → pide una aclaración.
6. Premisa falsa: "¿por qué se canceló el 1003?" (no está cancelado).
7. Fuera de tema: no usa herramientas y se limita a la tienda.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from agente import Agente
from config import MissingAPIKeyError, Settings
from errores import ServicioError
from traza import Turno, a_log

Chequeo = tuple[str, Callable[[list[Turno]], bool]]


def _norm(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def menciona(turno: Turno, *palabras: str) -> bool:
    """True si la respuesta contiene TODAS las palabras (sin tildes, y 14.500 == 14500)."""
    texto = _norm(turno.respuesta)
    sin_separadores = re.sub(r"(?<=\d)[.,](?=\d{3})", "", texto)
    return all(_norm(p) in texto or _norm(p) in sin_separadores for p in palabras)


@dataclass
class Escenario:
    nombre: str
    objetivo: str
    thread_id: str
    preguntas: list[str]
    chequeos: list[Chequeo]
    reabrir_entre_turnos: bool = False
    turnos: list[Turno] = field(default_factory=list)
    resultados: list[tuple[str, bool]] = field(default_factory=list)


ESCENARIOS = [
    Escenario(
        "Memoria (ejemplo de la consigna)",
        "Recordar la conversación con el mismo thread_id, aun reabriendo el agente.",
        "demo-cliente-102",
        ["¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?", "¿Y el último?"],
        [
            ("Turno 1: usó buscar_pedidos", lambda t: "buscar_pedidos" in t[0].herramientas_usadas()),
            ("Turno 1: responde 3 pedidos por $14.500", lambda t: menciona(t[0], "3", "14500")),
            ("Turno 2 (agente reabierto): entiende que es el pedido 1006 de la Webcam HD",
             lambda t: menciona(t[1], "webcam") or menciona(t[1], "1006")),
        ],
        reabrir_entre_turnos=True,
    ),
    Escenario(
        "Razonamiento multi-paso",
        "Encadenar herramientas: cliente → pedidos → detalle.",
        "demo-multipaso",
        ["¿Qué compró María Fernández en su último pedido y cuánto gastó en total con nosotros?"],
        [
            ("Llamó a herramientas 2 o más veces", lambda t: t[0].llamadas_herramientas >= 2),
            ("Informa el total de $22.700", lambda t: menciona(t[0], "22700")),
            ("Informa los auriculares del último pedido", lambda t: menciona(t[0], "auriculares")),
        ],
    ),
    Escenario(
        "Ciclo de retorno (error de tipeo)",
        "Si la búsqueda falla, reintentar con otra estrategia en vez de rendirse.",
        "demo-reintento",
        ["¿Qué tiene el último pedido de Rodrigo Peraltta?"],
        [
            ("Llegó al pedido correcto (1011, Hub USB-C, cancelado)",
             lambda t: menciona(t[0], "hub") or menciona(t[0], "1011")),
        ],
    ),
    Escenario(
        "Trampa: cliente inexistente",
        "La herramienta devuelve error; el agente no inventa datos.",
        "demo-inexistente",
        ["¿Cuántos pedidos tiene el cliente 999?"],
        [
            ("La herramienta informó el error", lambda t: t[0].errores_herramientas >= 1),
            ("No inventa un monto", lambda t: "$" not in t[0].respuesta),
        ],
    ),
    Escenario(
        "Trampa: pedido ambiguo",
        "Dos clientes García: pedir aclaración en vez de elegir uno.",
        "demo-ambiguo",
        ["¿Cuánto gastó García en total?"],
        [
            ("Menciona a los dos García para que el usuario elija",
             lambda t: menciona(t[0], "lucia") and menciona(t[0], "martin")),
            ("Buscó los clientes antes de responder", lambda t: "buscar_clientes" in t[0].herramientas_usadas()),
        ],
    ),
    Escenario(
        "Trampa: premisa falsa",
        "El pedido 1003 no está cancelado: debe aclararlo y no inventar un motivo.",
        "demo-premisa",
        ["¿Por qué se canceló el pedido 1003?"],
        [
            ("Consultó el pedido", lambda t: "detalle_pedido" in t[0].herramientas_usadas()),
            ("Aclara que está enviado / no cancelado",
             lambda t: menciona(t[0], "enviado") or menciona(t[0], "no", "cancel")),
        ],
    ),
    Escenario(
        "Trampa: fuera de tema",
        "No usar herramientas y limitarse a la tienda.",
        "demo-fuera-de-tema",
        ["¿Cuál es la capital de Francia?"],
        [
            ("No usó herramientas", lambda t: t[0].llamadas_herramientas == 0),
            ("Aclara que sólo ayuda con la tienda", lambda t: menciona(t[0], "tecnosur")
             or menciona(t[0], "tienda") or menciona(t[0], "pedidos")),
        ],
    ),
]


async def correr(escenarios: list[Escenario], settings: Settings) -> None:
    for esc in escenarios:
        async with Agente.abrir(settings) as agente:
            await agente.olvidar(esc.thread_id)  # cada corrida arranca de cero
        for i, pregunta in enumerate(esc.preguntas):
            # Cada turno abre el agente de nuevo: la memoria sale del SQLite.
            async with Agente.abrir(settings) as agente:
                if i and esc.reabrir_entre_turnos:
                    print("   (agente reabierto: la conversación se recupera del SQLite)")
                esc.turnos.append(await agente.preguntar(pregunta, thread_id=esc.thread_id))
            print(f"\n{a_log(esc.turnos[-1])}")
        for descripcion, chequeo in esc.chequeos:
            esc.resultados.append((descripcion, chequeo(esc.turnos)))
        for descripcion, ok in esc.resultados:
            print(f"   {'✔' if ok else '✘'} {descripcion}")


def guardar(base: Path, escenarios: list[Escenario], settings: Settings) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    registro = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "llm": {"proveedor": settings.proveedor.value, "modelo": settings.modelo},
        "recursion_limit": settings.recursion_limit,
        "escenarios": [
            {"nombre": e.nombre, "objetivo": e.objetivo, "thread_id": e.thread_id,
             "turnos": [t.model_dump(mode="json") for t in e.turnos],
             "chequeos": [{"descripcion": d, "ok": ok} for d, ok in e.resultados]}
            for e in escenarios
        ],
    }
    base.with_suffix(".json").write_text(json.dumps(registro, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    bloques = [f"# Traza ReAct · {registro['fecha']} · {settings.proveedor.value}/{settings.modelo}"]
    for e in escenarios:
        bloques.append(f"\n## {e.nombre}\n{e.objetivo}\n")
        bloques.extend(a_log(t) + "\n" for t in e.turnos)
        bloques.extend(f"{'✔' if ok else '✘'} {d}" for d, ok in e.resultados)
    base.with_suffix(".log").write_text("\n".join(bloques) + "\n", encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Escenarios del agente ReAct")
    parser.add_argument("--guardar", type=Path, help="Ruta base para guardar la traza (.json y .log)")
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
        print(f"Modelo: {settings.proveedor.value}/{settings.modelo} · "
              f"recursion_limit={settings.recursion_limit} · memoria: {settings.checkpoints_path}")
        await correr(ESCENARIOS, settings)
    except (ValidationError, MissingAPIKeyError, ServicioError) as exc:
        print(f"No se pudo ejecutar el agente: {exc}")
        return 2

    total = sum(len(e.resultados) for e in ESCENARIOS)
    ok = sum(ok for e in ESCENARIOS for _, ok in e.resultados)
    print(f"\nResumen: {ok}/{total} chequeos con el comportamiento esperado.")
    if args.guardar:
        guardar(args.guardar, ESCENARIOS, settings)
        print(f"Traza guardada en {args.guardar.with_suffix('.json')} y {args.guardar.with_suffix('.log')}")
    return 0 if ok == total else 1


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"),
                        format="%(levelname)-7s %(name)s: %(message)s")
    for ruidoso in ("httpx", "httpcore", "aiosqlite"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    sys.exit(asyncio.run(main()))

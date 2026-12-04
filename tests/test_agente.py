"""Tests offline del agente: grafo real, herramientas reales sobre SQLite y un LLM con guion."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import MessagesState
from pydantic import ValidationError

from agente import Agente
from config import Settings
from errores import ServicioError
from grafo import EstadoAgente, build_graph, sanear_historial
from herramientas import HerramientaError, crear_herramientas
from main import menciona
from tests.fakes import FakeToolModel, llamar, responder
from tienda import TiendaDB, pesos
from traza import a_log

RAIZ = Path(__file__).parent.parent


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(modelo="fake", db_path=tmp_path / "tienda.db",
                    checkpoints_path=tmp_path / "checkpoints.sqlite")


@pytest.fixture
def herramientas(tmp_path):
    db = TiendaDB(tmp_path / "h.db")
    run(db.inicializar())
    return {t.name: t for t in crear_herramientas(db)}


async def _preguntar(settings, guion, pregunta, thread="t1"):
    llm = FakeToolModel(guion=guion)
    async with Agente.abrir(settings, llm=llm) as agente:
        return await agente.preguntar(pregunta, thread_id=thread), llm


# ---------------------------------------------------------------- herramientas

def test_cliente_102_como_en_la_consigna(herramientas):
    r = run(herramientas["buscar_pedidos"].ainvoke({"cliente_id": 102}))
    assert r["cantidad_pedidos"] == 3 and r["total_facturado"] == 14500
    assert r["total_formateado"] == "$14.500" and r["pedidos"][-1]["pedido_id"] == 1006


def test_busqueda_de_clientes_sin_tildes_ni_mayusculas(herramientas):
    r = run(herramientas["buscar_clientes"].ainvoke({"nombre": "maria fernandez"}))
    assert [c["cliente_id"] for c in r] == [101]
    assert len(run(herramientas["buscar_clientes"].ainvoke({"nombre": "GARCÍA"}))) == 2


def test_cancelados_no_suman_al_total(herramientas):
    r = run(herramientas["buscar_pedidos"].ainvoke({"cliente_id": 103}))
    assert r["cantidad_pedidos"] == 1 and r["cancelados"] == 1 and r["total_facturado"] == 85000


def test_detalle_con_motivo_solo_si_esta_cancelado(herramientas):
    assert run(herramientas["detalle_pedido"].ainvoke({"pedido_id": 1003}))["motivo_cancelacion"] is None
    cancelado = run(herramientas["detalle_pedido"].ainvoke({"pedido_id": 1011}))
    assert cancelado["estado"] == "cancelado" and cancelado["motivo_cancelacion"]


@pytest.mark.parametrize("nombre,args", [("buscar_pedidos", {"cliente_id": 999}),
                                         ("detalle_pedido", {"pedido_id": 1}),
                                         ("buscar_clientes", {"nombre": "Peraltta"})])
def test_errores_esperables_dan_pistas(herramientas, nombre, args):
    with pytest.raises(HerramientaError, match="buscar_clientes|buscar_pedidos|Reintentá"):
        run(herramientas[nombre].ainvoke(args))


def test_docstrings_descriptivos(herramientas):
    for t in herramientas.values():
        assert len(t.description) > 200, t.name  # el LLM decide sólo con esta descripción
        assert all(p.get("description") for p in t.args_schema.model_json_schema()["properties"].values())


def test_prompt_y_docstrings_cubren_los_fallos_de_la_primera_corrida(herramientas):
    """Ajustes tras la corrida real 1 (ver README): encadenar sin pedir permiso,
    buscar el cliente antes de preguntar y nombrar las opciones al pedir aclaración."""
    from grafo import SYSTEM_PROMPT

    assert "pidas permiso" in SYSTEM_PROMPT and "TODAS las partes" in SYSTEM_PROMPT
    assert "SIEMPRE con buscar_clientes" in SYSTEM_PROMPT
    assert "nombre y ciudad" in herramientas["buscar_clientes"].description
    assert "en el mismo turno" in herramientas["buscar_pedidos"].description


def test_formato_de_pesos():
    assert pesos(14500) == "$14.500" and pesos(85000) == "$85.000"


# ---------------------------------------------------------------- grafo

def test_estado_hereda_de_messages_state():
    assert MessagesState in EstadoAgente.__orig_bases__  # TypedDict: se verifica la herencia declarada
    from typing import get_type_hints

    assert {"messages", "llamadas_llm"} <= set(get_type_hints(EstadoAgente))


def test_estructura_del_grafo(herramientas):
    grafo = build_graph(FakeToolModel(guion=[responder("x")]), list(herramientas.values()))
    g = grafo.get_graph()
    assert {"agente", "tools"} <= set(g.nodes)
    aristas = {(a.source, a.target, a.conditional) for a in g.edges}
    assert ("agente", "tools", True) in aristas and ("agente", "__end__", True) in aristas
    assert ("tools", "agente", False) in aristas
    assert "tools" in g.draw_mermaid()


def test_bind_tools_recibe_las_tres_herramientas(settings):
    _, llm = run(_preguntar(settings, [responder("Hola")], "Hola"))
    assert llm.registro["tools"] == ["buscar_clientes", "buscar_pedidos", "detalle_pedido"]


# ---------------------------------------------------------------- ciclo ReAct

def test_ejemplo_de_la_consigna(settings):
    turno, _ = run(_preguntar(settings, [
        llamar("buscar_pedidos", cliente_id=102),
        responder("El cliente 102 tuvo 3 pedidos por un total de $14.500."),
    ], "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"))
    assert turno.herramientas_usadas() == ["buscar_pedidos"]
    assert turno.pasos[1].contenido["total_facturado"] == 14500
    assert menciona(turno, "3", "14500") and turno.llamadas_llm == 2


def test_razonamiento_multipaso(settings):
    turno, _ = run(_preguntar(settings, [
        llamar("buscar_clientes", nombre="María Fernández"),
        llamar("buscar_pedidos", cliente_id=101),
        llamar("detalle_pedido", pedido_id=1003),
        responder("Gastó $22.700; en su último pedido compró auriculares y un pad."),
    ], "¿Qué compró María Fernández en su último pedido y cuánto gastó?"))
    assert turno.llamadas_herramientas == 3
    assert [p.tipo for p in turno.pasos] == ["accion", "observacion"] * 3


def test_error_vuelve_al_modelo_y_reintenta(settings):
    """Ciclo de retorno: el ToolMessage de error llega al modelo, que corrige el pedido."""
    turno, llm = run(_preguntar(settings, [
        llamar("buscar_clientes", nombre="Rodrigo Peraltta"),
        llamar("buscar_clientes", nombre="Rodrigo"),
        responder("Encontré a Rodrigo Peralta (105)."),
    ], "¿Quién es Rodrigo Peraltta?"))
    assert turno.errores_herramientas == 1 and turno.llamadas_herramientas == 2
    error = [m for m in llm.registro["mensajes"][1] if isinstance(m, ToolMessage)][-1]
    assert error.status == "error" and "Reintentá" in error.content


def test_argumentos_invalidos_vuelven_al_modelo(settings):
    turno, _ = run(_preguntar(settings, [
        llamar("buscar_pedidos", cliente_id="ciento dos"),
        llamar("buscar_pedidos", cliente_id=102),
        responder("3 pedidos."),
    ], "pedidos del 102"))
    assert turno.errores_herramientas == 1
    assert "argumentos inválidos" in turno.pasos[1].contenido


def test_responde_sin_herramientas_si_no_hacen_falta(settings):
    turno, _ = run(_preguntar(settings, [responder("Sólo puedo ayudarte con TecnoSur.")],
                              "¿Cuál es la capital de Francia?"))
    assert turno.llamadas_herramientas == 0 and turno.llamadas_llm == 1


# ---------------------------------------------------------------- memoria (thread_id + SQLite)

def test_memoria_entre_procesos_con_el_mismo_thread(settings):
    run(_preguntar(settings, [llamar("buscar_pedidos", cliente_id=102), responder("3 pedidos.")],
                   "¿Pedidos del cliente 102?", thread="sesion"))
    # Agente nuevo (otro "proceso"): sólo comparte el archivo SQLite.
    _, llm = run(_preguntar(settings, [responder("Fue el 1006.")], "¿Y el último?", thread="sesion"))
    recibidos = llm.registro["mensajes"][0]
    assert [m.type for m in recibidos] == ["system", "human", "ai", "tool", "ai", "human"]
    assert settings.checkpoints_path.exists()


def test_threads_distintos_no_comparten_memoria(settings):
    run(_preguntar(settings, [responder("Hola")], "Soy del hilo A", thread="A"))
    _, llm = run(_preguntar(settings, [responder("Hola")], "Soy del hilo B", thread="B"))
    assert [m.type for m in llm.registro["mensajes"][0]] == ["system", "human"]


def test_olvidar_en_una_base_nueva_no_falla(settings):
    async def flujo():
        async with Agente.abrir(settings, llm=FakeToolModel(guion=[responder("ok")])) as a:
            await a.olvidar("nunca-usado")
            return await a.historial("nunca-usado")

    assert run(flujo()) == []


def test_olvidar_un_thread(settings):
    async def flujo():
        async with Agente.abrir(settings, llm=FakeToolModel(guion=[responder("ok")])) as a:
            await a.preguntar("hola", thread_id="x")
            await a.olvidar("x")
            return await a.historial("x")

    assert run(flujo()) == []


# ---------------------------------------------------------------- límites y estado sucio

def test_recursion_limit_corta_el_bucle(settings):
    infinito = [llamar("buscar_pedidos", cliente_id=102)]  # el modelo nunca termina
    turno, llm = run(_preguntar(settings, infinito, "loop"))
    assert turno.aviso and "límite de 10 pasos" in turno.aviso
    assert llm.registro["llamadas"] <= settings.recursion_limit


def test_despues_de_cortar_el_hilo_sigue_usable(settings):
    run(_preguntar(settings, [llamar("buscar_pedidos", cliente_id=102)], "loop", thread="h"))
    turno, llm = run(_preguntar(settings, [responder("Listo.")], "¿Seguís ahí?", thread="h"))
    assert turno.respuesta == "Listo."
    for m in llm.registro["mensajes"][0]:  # ningún tool_call sin su respuesta
        if isinstance(m, AIMessage) and m.tool_calls:
            ids = {x.tool_call_id for x in llm.registro["mensajes"][0] if isinstance(x, ToolMessage)}
            assert all(tc["id"] in ids for tc in m.tool_calls)


def test_sanear_historial_quita_tool_calls_huerfanos():
    huerfano = AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "c1"}])
    assert sanear_historial([HumanMessage("a"), huerfano]) == [HumanMessage("a")]


def test_historial_largo_se_recorta_al_enviar(settings):
    settings = settings.model_copy(update={"max_tokens_historial": 500})
    for i in range(12):
        run(_preguntar(settings, [responder("respuesta " + "x" * 400)], f"pregunta {i} " + "y" * 400,
                       thread="largo"))
    turno, llm = run(_preguntar(settings, [responder("ok")], "última", thread="largo"))
    enviados = llm.registro["mensajes"][0]
    assert len(enviados) < 10 and enviados[1].type == "human"  # recortado, empieza en el usuario

    async def total():
        async with Agente.abrir(settings, llm=FakeToolModel(guion=[responder("x")])) as a:
            return len(await a.historial("largo"))

    assert run(total()) == 26  # el checkpoint conserva todo


# ---------------------------------------------------------------- excepciones acotadas (regla 1)

def test_un_bug_en_una_herramienta_no_se_oculta(settings, monkeypatch):
    async def roto(self, cliente_id):
        raise KeyError("bug de programación")

    monkeypatch.setattr(TiendaDB, "cliente", roto)
    with pytest.raises(KeyError):
        run(_preguntar(settings, [llamar("buscar_pedidos", cliente_id=102)], "pedidos 102"))


def test_falla_del_proveedor_es_error_controlado(settings):
    with pytest.raises(ServicioError, match="ConnectionError"):
        run(_preguntar(settings, [ConnectionError("Ollama no responde")], "hola"))


# ---------------------------------------------------------------- traza

def test_traza_json_y_log(settings):
    turno, _ = run(_preguntar(settings, [
        llamar("buscar_pedidos", cliente_id=102), responder("3 pedidos por $14.500."),
    ], "¿Cuántos pedidos tuvo el cliente 102?", thread="demo"))
    json.dumps(turno.model_dump(mode="json"))
    log = a_log(turno)
    assert 'Usuario: "¿Cuántos pedidos tuvo el cliente 102?"' in log
    assert "→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)" in log
    assert '"total_facturado": 14500' in log and 'Respuesta: "3 pedidos por $14.500."' in log


def test_menciona_normaliza_montos_y_tildes():
    from traza import Turno

    t = Turno(thread_id="x", pregunta="p", respuesta="Gastó $22.700 en Auriculares",
              llamadas_herramientas=0, errores_herramientas=0, llamadas_llm=1, duracion_s=0)
    assert menciona(t, "22700", "auriculares") and not menciona(t, "14500")


# ---------------------------------------------------------------- configuración y CLI

def test_settings_validan():
    with pytest.raises(ValidationError):
        Settings(modelo="x", recursion_limit=2)


def test_proveedor_pago_sin_key_da_mensaje_claro(tmp_path):
    env = {**os.environ, "LLM_PROVIDER": "openai", "OPENAI_API_KEY": "",
           "DB_PATH": str(tmp_path / "t.db"), "CHECKPOINTS_PATH": str(tmp_path / "c.sqlite")}
    r = subprocess.run([sys.executable, "agente.py", "hola"], cwd=RAIZ, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "OPENAI_API_KEY" in r.stdout and "Traceback" not in r.stderr

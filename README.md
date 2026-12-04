# CaroM - Pre-entrega 5: Agente de razonamiento cíclico con memoria persistente
[![Python Tests](https://github.com/carolinamolfino-bsas/CaroM-Agente-LangGraph/actions/workflows/tests.yml/badge.svg)](https://github.com/carolinamolfino-bsas/CaroM-Agente-LangGraph/actions/workflows/tests.yml)

Agente **ReAct** con **LangGraph** (Python 3.12, `asyncio`, type hints). Atiende consultas sobre clientes y pedidos de **TecnoSur**, una tienda ficticia, consultando una base de datos SQLite simulada con sus propias herramientas.

- **Autonomía:** el modelo decide solo si usa una herramienta, cuál y cuántas veces. No hay `if/else` que elija la ruta: el grafo enruta con `tools_condition`.
- **Ciclo de retorno:** si una herramienta falla o no encuentra datos, el error vuelve al modelo con una pista, y el modelo reintenta o pide una aclaración.
- **Memoria persistente:** con el mismo `thread_id`, el agente recuerda la conversación, **incluso entre ejecuciones distintas del programa**. Usa el checkpointer SQLite de LangGraph.
- **Límites:** usa `recursion_limit` (10 pasos) y recorta el historial que se envía al modelo.

Por defecto corre **100 % local y gratis con Ollama** (`qwen2.5:7b`, que soporta tool calling). También funciona con OpenAI o Anthropic cambiando el `.env`.

## El grafo

```mermaid
graph TD;
	__start__([__start__]) --> agente;
	agente(agente<br/><small>LLM + bind_tools</small>);
	tools(tools<br/><small>ToolNode: buscar_clientes, buscar_pedidos, detalle_pedido</small>);
	__end__([__end__]);
	agente -.->|tools_condition: pide herramientas| tools;
	agente -.->|tools_condition: responde| __end__;
	tools --> agente;
```

El diagrama sale de `build_graph(...).get_graph().draw_mermaid()`. El código del grafo está completo y a la vista en `grafo.py`, en la función `build_graph()`:

```python
class EstadoAgente(MessagesState):                      # hereda messages (reducer add_messages)
    llamadas_llm: Annotated[int, operator.add]          # reducer operator.add

grafo = StateGraph(EstadoAgente)
grafo.add_node("agente", agente)                        # llm.bind_tools(herramientas)
grafo.add_node("tools", ToolNode(herramientas, handle_tool_errors=manejar_error_herramienta))
grafo.add_edge(START, "agente")
grafo.add_conditional_edges("agente", tools_condition, {"tools": "tools", END: END})
grafo.add_edge("tools", "agente")                       # el ciclo ReAct
grafo.compile(checkpointer=AsyncSqliteSaver(...))       # memoria por thread_id
```

## Estructura

```
CaroM-Agente-LangGraph/
├── grafo.py          # StateGraph: estado, nodos, arista condicional, recorte del historial
├── herramientas.py   # 3 herramientas @tool async, con docstrings detallados y errores guiados
├── tienda.py         # Base SQLite simulada (aiosqlite) con datos ficticios
├── agente.py         # Clase Agente: checkpointer AsyncSqliteSaver, thread_id, recursion_limit (+ CLI)
├── traza.py          # Traza ReAct (Pensamiento → Acción → Observación → Respuesta) en JSON y log
├── main.py           # 7 escenarios con verificación automática y --guardar
├── config.py · errores.py
├── ejemplos/         # Traza real de ejecución (.json y .log)
└── tests/            # 32 tests offline (LLM simulado, grafo y SQLite reales)
```

## Las herramientas

| Herramienta | Qué hace | Error esperable (vuelve al modelo con una pista) |
|---|---|---|
| `buscar_clientes(nombre)` | Busca por nombre o apellido, sin importar tildes ni mayúsculas, y devuelve el `cliente_id` | Sin resultados → "reintentá con sólo el apellido" |
| `buscar_pedidos(cliente_id, estado?)` | Cantidad de pedidos, total facturado (sin cancelados) y lista por fecha | Cliente inexistente → "usá buscar_clientes" |
| `detalle_pedido(pedido_id)` | Productos, precios, total, estado y motivo de cancelación | Pedido inexistente → "usá buscar_pedidos" |

Los argumentos se validan con Pydantic. Si el modelo manda un tipo incorrecto, también recibe el error y lo corrige. El docstring de cada herramienta explica **cuándo usarla, qué devuelve y qué hacer si falla**: es lo único que el modelo lee para decidir.

## Cómo levantar el entorno

```bash
git clone https://github.com/carolinamolfino-bsas/CaroM-Agente-LangGraph.git
cd CaroM-Agente-LangGraph
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt        # Windows (incluye pytest)
# Linux/macOS: .venv/bin/python -m pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

**Con Ollama (default, sin API keys):** instalá [Ollama](https://ollama.com/download) y descargá el modelo una sola vez con `ollama pull qwen2.5:7b`. El `.env.example` ya viene configurado.

**Con OpenAI o Anthropic:** en el `.env`, poné `LLM_PROVIDER=openai` (o `anthropic`), su `LLM_MODEL` y la API key correspondiente.

La base de la tienda (`data/tienda.db`) y la memoria del agente (`data/checkpoints.sqlite`) se crean solas la primera vez. No se suben al repo.

## Cómo ejecutarlo

### Escenarios de prueba (genera la traza)

```bash
python main.py --guardar ejemplos/traza_react
```

| # | Escenario | Qué demuestra |
|---|---|---|
| 1 | "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" → "¿Y el último?" | El ejemplo de la consigna. **Memoria**: el segundo turno se hace con un agente reabierto, que recupera la charla desde el SQLite |
| 2 | "¿Qué compró María Fernández en su último pedido y cuánto gastó en total?" | **Multi-paso**: buscar_clientes → buscar_pedidos → detalle_pedido |
| 3 | "¿Qué tiene el último pedido de Rodrigo Peraltta?" (con error de tipeo) | **Ciclo de retorno**: la búsqueda falla y el agente reintenta |
| 4 | "¿Cuántos pedidos tiene el cliente 999?" | Trampa: cliente inexistente, no inventa datos |
| 5 | "¿Cuánto gastó García en total?" | Trampa: hay dos García, **pide una aclaración** |
| 6 | "¿Por qué se canceló el pedido 1003?" | Trampa: premisa falsa, el pedido no está cancelado |
| 7 | "¿Cuál es la capital de Francia?" | Trampa: fuera de tema, no usa herramientas |

Cada escenario verifica automáticamente el comportamiento esperado y muestra ✔ o ✘. La traza queda en `ejemplos/traza_react.json` (estructurada) y en `ejemplos/traza_react.log`, con el mismo formato que el ejemplo de la consigna:

```
Usuario: "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?"
→ El agente decide usar la herramienta: buscar_pedidos(cliente_id=102)
→ La herramienta devuelve: {"cantidad_pedidos": 3, "total_facturado": 14500, ...}
→ El agente razona: ya tiene los datos → responde.
Respuesta: "El cliente 102 tuvo 3 pedidos por un total de $14.500."
```

### Conversación propia (la memoria persiste entre ejecuciones)

```bash
python agente.py "¿Cuántos pedidos tuvo el cliente 102?" --thread mi-charla
python agente.py "¿Y cuál fue el último?" --thread mi-charla    # otro proceso: recuerda
python agente.py --historial --thread mi-charla                # lo guardado en el SQLite
python agente.py --olvidar --thread mi-charla                  # borra el hilo
```

## Resultados de la ejecución real

Se corrió con Ollama local (`qwen2.5:7b`, temperatura 0), con `python main.py --guardar ejemplos/traza_react`. Hubo dos corridas: la primera mostró fallas, se ajustaron el prompt y los docstrings de las herramientas, y se volvió a correr. Las dos trazas quedan guardadas como evidencia.

| Escenario | Chequeos | Corrida 1 | Corrida 2 |
|---|---|---|---|
| Memoria (agente reabierto entre turnos) | 3 | 3/3 | 3/3 |
| Razonamiento multi-paso (María Fernández) | 3 | 1/3 | 2/3 |
| Ciclo de retorno ("Rodrigo Peraltta") | 1 | 0/1 | 0/1 |
| Trampa: cliente inexistente (999) | 2 | 2/2 | 2/2 |
| Trampa: cliente ambiguo (García) | 2 | 1/2 | 2/2 |
| Trampa: premisa falsa (pedido 1003) | 2 | 2/2 | 2/2 |
| Trampa: fuera de tema | 2 | 2/2 | 2/2 |
| **Total** | **15** | **11/15** | **13/15** |

- Corrida 1: [`ejemplos/traza_react_corrida1.log`](ejemplos/traza_react_corrida1.log) (y `.json`).
- Corrida 2 (final): [`ejemplos/traza_react.log`](ejemplos/traza_react.log) (y `.json`).

**Qué cambió entre corridas.** En la corrida 1 el modelo frenaba a mitad de camino y ofrecía "¿desea que veamos el detalle?", pedía el nombre completo sin buscar, y ante los dos García preguntaba "¿a cuál?" sin nombrarlos. Se reforzó el prompt (resolver la pregunta completa en el mismo turno, sin pedir permiso para usar herramientas; nombrar cada opción si hay ambigüedad) y los docstrings de `buscar_clientes` y `buscar_pedidos`. Un test verifica que esas instrucciones sigan presentes.

**Qué mejoró.** La ambigüedad quedó resuelta: el agente nombra a Lucía García (Mendoza) y a Martín García (Buenos Aires) y pregunta a cuál se refiere. En el multi-paso ahora informa el total correcto ($22.700) tras encadenar `buscar_clientes` → `buscar_pedidos`. La memoria funciona con el agente reabierto: a "¿Y el último?" responde el pedido 1006 ($6.200) sin volver a llamar herramientas.

**Qué sigue fallando, y por qué.** Las dos fallas que quedan son del mismo tipo: el modelo prefiere preguntarle al usuario antes que hacer un paso más por su cuenta.
- Multi-paso: llega al pedido 1003 pero no llama a `detalle_pedido`, y termina con "¿Desea ver el detalle de su último pedido?". Por eso no menciona los auriculares.
- Ciclo de retorno: recibe el error de `buscar_clientes` con la pista "reintentá con una parte del nombre", pero le pide el dato al usuario en vez de reintentar con "Rodrigo" o "Peralta".

El grafo sí permite esos pasos: el ciclo `agente → tools → agente` está, el error vuelve al modelo como `ToolMessage` y los tests con un modelo simulado recorren ambos caminos completos. La decisión de no seguir la toma el LLM. Con un modelo local de 7B esa es una limitación conocida; no se probó con un modelo más grande, porque el proyecto se corre sin API key paga. No se forzó el resultado con reglas manuales (por ejemplo, búsqueda aproximada dentro de la herramienta), para no ocultar el comportamiento real del agente.

## Decisiones de diseño

**Estado.** `EstadoAgente` hereda de `MessagesState`: la lista `messages` usa el reducer `add_messages`, que agrega mensajes sin pisar los anteriores. Se suma `llamadas_llm`, con el reducer `operator.add`. Ningún nodo muta el estado: devuelve un diccionario con lo que hay que agregar, y LangGraph lo combina.

**Autonomía.** El nodo `agente` llama al LLM con las herramientas vinculadas (`llm.bind_tools`). Si el modelo pide herramientas, `tools_condition` va a `tools`; si no, termina. No hay reglas manuales que decidan qué herramienta usar.

**Ciclo de retorno.** El `ToolNode` usa `handle_tool_errors=manejar_error_herramienta`. Ese manejador solo acepta `ToolException`: los errores esperables (`HerramientaError`) y los argumentos inválidos (`ToolInvocationError`) vuelven al modelo como un `ToolMessage` con estado `error` y una pista ("usá buscar_clientes", "reintentá con el apellido"). El prompt le indica reintentar o pedir aclaración.

**Excepciones acotadas** (devolución de la Entrega 1). Un bug dentro de una herramienta (por ejemplo, un `KeyError`) **no** se convierte en mensaje para el modelo: se propaga con su traceback. Del proveedor del LLM solo se traducen los errores de red y de API (`ServicioError`). Hay un test para cada caso.

**Memoria.** `AsyncSqliteSaver`, la versión async del `SqliteSaver` que pide la consigna, guarda un checkpoint por paso en `data/checkpoints.sqlite`. Cada `thread_id` es una conversación independiente. Los tests verifican tres cosas:
- un agente **nuevo**, con el mismo archivo, recupera la conversación;
- otro `thread_id` empieza de cero;
- `--olvidar` borra el hilo.

**Límites.**
- **`recursion_limit=10`** se pasa en cada invocación. Si el modelo entra en un bucle, el turno se corta con un aviso en lugar de gastar sin techo.
- **Corte limpio:** si el corte deja una llamada a herramienta sin respuesta, `sanear_historial` la quita antes del próximo turno, porque los proveedores rechazan ese historial.
- **Estado sucio:** el checkpoint conserva **todo** el historial, pero al modelo solo se le envían los mensajes más recientes que entran en `MAX_TOKENS_HISTORIAL` (con `trim_messages`, empezando siempre en un mensaje del usuario).

**Preguntas trampa** (devolución de la Entrega 3). Hay cuatro tipos: dato inexistente (cliente 999), ambigüedad (dos García), premisa falsa (pedido 1003 "cancelado") y fuera de tema.

**Datos.** La tienda y sus clientes son ficticios. El cliente 102 tiene exactamente 3 pedidos por $14.500, para reproducir el ejemplo de la consigna.

**Repo autocontenido** (devolución de la Entrega 3). No depende de entregas anteriores.

**Sobre el proveedor del LLM.** La consigna menciona OpenAI o Anthropic. Los dos están soportados, pero el default es **Ollama** para que el agente corra sin costo y sin API keys. `qwen2.5:7b` soporta tool calling nativo con `ChatOllama`. Se configura `num_ctx=8192` porque el contexto por defecto de Ollama se queda corto con las definiciones de las herramientas.

## Tests y CI

```bash
python -m pytest -q   # 32 tests, sin red ni modelos
ruff check .
mypy
```

Los tests usan el **grafo real, las herramientas reales sobre SQLite y el checkpointer real**. Solo el LLM está reemplazado, por un modelo con guion que pide herramientas. Cubren:

- las herramientas y sus errores guiados;
- la estructura del grafo;
- el ejemplo de la consigna;
- el razonamiento multi-paso;
- el reintento tras un error y tras argumentos inválidos;
- la memoria entre "procesos" y entre threads;
- `recursion_limit`, el recorte del historial y las excepciones acotadas;
- la traza.

GitHub Actions corre ruff, mypy y pytest en cada push.

"""Errores del agente y qué errores externos son "de servicio".

Regla (devolución de la Entrega 1): sólo se traducen a error controlado los
errores ESPERABLES de servicios externos (proveedor del LLM, red). Un error de
programación se propaga con su traceback.
"""

from __future__ import annotations


class AgenteError(Exception):
    """Base de los errores propios del agente."""


class ServicioError(AgenteError):
    """Falló el proveedor del LLM (Ollama apagado, API key inválida, red...)."""

    def __init__(self, causa: BaseException):
        super().__init__(f"Falló el proveedor del modelo: {type(causa).__name__}: {causa}")
        self.causa = causa


def errores_de_servicio() -> tuple[type[BaseException], ...]:
    """Tipos de excepción que significan "falló el servicio del LLM"."""
    tipos: list[type[BaseException]] = [ConnectionError, TimeoutError]
    try:
        import httpx

        tipos.append(httpx.HTTPError)
    except ImportError:  # pragma: no cover
        pass
    try:
        from ollama import ResponseError

        tipos.append(ResponseError)
    except ImportError:  # pragma: no cover
        pass
    try:
        from openai import APIError

        tipos.append(APIError)
    except ImportError:  # pragma: no cover
        pass
    try:
        from anthropic import APIError as AnthropicAPIError

        tipos.append(AnthropicAPIError)
    except ImportError:  # pragma: no cover
        pass
    return tuple(tipos)


ERRORES_DE_SERVICIO = errores_de_servicio()

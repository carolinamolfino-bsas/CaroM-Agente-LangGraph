"""Base de datos simulada de "TecnoSur", una tienda FICTICIA de accesorios de computación.

Es una base SQLite real, creada automáticamente la primera vez a partir de los
datos de este archivo (los datos son inventados para el ejercicio). El acceso
es asíncrono con aiosqlite.

Datos pensados para las pruebas:
- Cliente 102 (Juan Pérez): 3 pedidos por $14.500, como en el ejemplo de la consigna.
- Dos clientes "García" (103 y 104): obligan al agente a pedir una aclaración.
- Pedidos cancelados con motivo, y el pedido 1003 "enviado" (sirve para una
  pregunta con premisa falsa: "¿por qué se canceló el 1003?").
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import aiosqlite

ESQUEMA = """
CREATE TABLE clientes (
    cliente_id INTEGER PRIMARY KEY,
    nombre     TEXT NOT NULL,
    ciudad     TEXT NOT NULL,
    email      TEXT NOT NULL
);
CREATE TABLE productos (
    producto_id INTEGER PRIMARY KEY,
    nombre      TEXT NOT NULL,
    precio      INTEGER NOT NULL
);
CREATE TABLE pedidos (
    pedido_id          INTEGER PRIMARY KEY,
    cliente_id         INTEGER NOT NULL REFERENCES clientes(cliente_id),
    fecha              TEXT NOT NULL,
    estado             TEXT NOT NULL CHECK (estado IN ('pendiente', 'enviado', 'entregado', 'cancelado')),
    motivo_cancelacion TEXT
);
CREATE TABLE items (
    pedido_id       INTEGER NOT NULL REFERENCES pedidos(pedido_id),
    producto_id     INTEGER NOT NULL REFERENCES productos(producto_id),
    cantidad        INTEGER NOT NULL,
    precio_unitario INTEGER NOT NULL
);
"""

CLIENTES = [
    (101, "María Fernández", "Córdoba", "maria.fernandez@ejemplo.com"),
    (102, "Juan Pérez", "Rosario", "juan.perez@ejemplo.com"),
    (103, "Lucía García", "Mendoza", "lucia.garcia@ejemplo.com"),
    (104, "Martín García", "Buenos Aires", "martin.garcia@ejemplo.com"),
    (105, "Rodrigo Peralta", "La Plata", "rodrigo.peralta@ejemplo.com"),
    (106, "Sofía Benítez", "Salta", "sofia.benitez@ejemplo.com"),
]

PRODUCTOS = [
    (1, "Mouse inalámbrico", 3500),
    (2, "Teclado mecánico", 9800),
    (3, "Auriculares con micrófono", 7200),
    (4, "Cable USB-C (1 m)", 1500),
    (5, "Hub USB-C 4 puertos", 4800),
    (6, "Monitor 24 pulgadas", 85000),
    (7, "Webcam HD", 6200),
    (8, "Pad para mouse", 1200),
]

# (pedido_id, cliente_id, fecha, estado, motivo_cancelacion, [(producto_id, cantidad)])
PEDIDOS: list[tuple[int, int, str, str, str | None, list[tuple[int, int]]]] = [
    (1001, 101, "2026-08-03", "entregado", None, [(2, 1)]),
    (1002, 101, "2026-09-15", "entregado", None, [(4, 3)]),
    (1003, 101, "2026-10-28", "enviado", None, [(3, 1), (8, 1)]),
    (1004, 102, "2026-07-10", "entregado", None, [(1, 1)]),
    (1005, 102, "2026-09-02", "entregado", None, [(5, 1)]),
    (1006, 102, "2026-11-05", "enviado", None, [(7, 1)]),
    (1007, 103, "2026-10-01", "entregado", None, [(6, 1)]),
    (1008, 103, "2026-11-10", "cancelado", "Sin stock del producto", [(3, 1)]),
    (1009, 104, "2026-09-20", "entregado", None, [(2, 1), (1, 1)]),
    (1010, 105, "2026-08-12", "entregado", None, [(3, 1)]),
    (1011, 105, "2026-11-18", "cancelado", "Cancelado por el cliente", [(5, 1)]),
]


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes, para buscar nombres sin importar cómo se escriban."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c)).strip()


def pesos(monto: int) -> str:
    """14500 -> '$14.500' (formato argentino)."""
    return "$" + f"{monto:,}".replace(",", ".")


class TiendaDB:
    """Acceso asíncrono (aiosqlite) a la base de la tienda."""

    def __init__(self, path: Path) -> None:
        self.path = path

    async def inicializar(self) -> None:
        """Crea la base con los datos de ejemplo si todavía no existe."""
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        precios = {p[0]: p[2] for p in PRODUCTOS}
        async with aiosqlite.connect(self.path) as db:
            await db.executescript(ESQUEMA)
            await db.executemany("INSERT INTO clientes VALUES (?, ?, ?, ?)", CLIENTES)
            await db.executemany("INSERT INTO productos VALUES (?, ?, ?)", PRODUCTOS)
            for pedido_id, cliente_id, fecha, estado, motivo, items in PEDIDOS:
                await db.execute("INSERT INTO pedidos VALUES (?, ?, ?, ?, ?)",
                                 (pedido_id, cliente_id, fecha, estado, motivo))
                await db.executemany(
                    "INSERT INTO items VALUES (?, ?, ?, ?)",
                    [(pedido_id, prod, cant, precios[prod]) for prod, cant in items],
                )
            await db.commit()

    async def _consultar(self, sql: str, parametros: tuple[Any, ...] = ()) -> list[aiosqlite.Row]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(sql, parametros) as cursor:
                return list(await cursor.fetchall())

    async def clientes(self) -> list[dict[str, Any]]:
        filas = await self._consultar("SELECT cliente_id, nombre, ciudad FROM clientes ORDER BY cliente_id")
        return [dict(f) for f in filas]

    async def cliente(self, cliente_id: int) -> dict[str, Any] | None:
        filas = await self._consultar(
            "SELECT cliente_id, nombre, ciudad FROM clientes WHERE cliente_id = ?", (cliente_id,))
        return dict(filas[0]) if filas else None

    async def pedidos_de(self, cliente_id: int) -> list[dict[str, Any]]:
        filas = await self._consultar(
            """SELECT p.pedido_id, p.fecha, p.estado, SUM(i.cantidad * i.precio_unitario) AS total
               FROM pedidos p JOIN items i USING (pedido_id)
               WHERE p.cliente_id = ? GROUP BY p.pedido_id ORDER BY p.fecha""",
            (cliente_id,),
        )
        return [dict(f) for f in filas]

    async def pedido(self, pedido_id: int) -> dict[str, Any] | None:
        cabecera = await self._consultar(
            """SELECT p.pedido_id, p.fecha, p.estado, p.motivo_cancelacion, c.cliente_id,
                      c.nombre AS cliente
               FROM pedidos p JOIN clientes c USING (cliente_id) WHERE p.pedido_id = ?""",
            (pedido_id,),
        )
        if not cabecera:
            return None
        items = await self._consultar(
            """SELECT pr.nombre AS producto, i.cantidad, i.precio_unitario,
                      i.cantidad * i.precio_unitario AS subtotal
               FROM items i JOIN productos pr USING (producto_id) WHERE i.pedido_id = ?""",
            (pedido_id,),
        )
        return {**dict(cabecera[0]), "items": [dict(i) for i in items]}

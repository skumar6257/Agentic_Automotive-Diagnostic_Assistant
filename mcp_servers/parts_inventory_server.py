"""
MCP Server: Automotive Parts Inventory & Purchase Orders (SQLite)
Exposes read-only stock lookup and stateful part reservation tools over stdio JSON-RPC.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

from mcp.server import MCPServer

# Resolve DB path relative to project root so it works from any working directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "parts_inventory.db")

# High-risk threshold: parts >= $100 or out-of-stock trigger Human-in-the-Loop approval
HITL_COST_THRESHOLD_USD = 100.0

SEED_PARTS = [
    ("TOY-IGN-90919", "Ignition Coil Pack (OEM Denso)", "P0300,P0301,P0302,P0303,P0304", "2018 Toyota Camry", 6, 124.50, "A-14"),
    ("SPK-IRID-4702", "Iridium Spark Plug Set (4-Pack)", "P0300,P0301,P0302,P0303,P0304", "2018 Toyota Camry, 2012 Ford Focus", 18, 48.00, "B-03"),
    ("MAF-SENS-22204", "Mass Air Flow (MAF) & IAT Sensor Assembly", "P0101,P0102,P0113,P0171", "2018 Toyota Camry", 3, 165.00, "A-08"),
    ("IAT-PROBE-8942", "Intake Air Temperature (IAT) Thermistor Probe", "P0112,P0113", "Universal OEM", 0, 34.95, "C-11"),
    ("O2-BANK1-89467", "Upstream Air/Fuel Ratio O2 Sensor", "P0131,P0171,P0420", "2018 Toyota Camry, 2012 Ford Focus", 4, 142.00, "A-21"),
    ("VAC-HOSE-KIT01", "PCV & Intake Vacuum Hose Kit", "P0171,P0300,P0505", "Universal OEM", 12, 29.50, "D-04"),
    ("FUEL-INJ-23250", "Direct Fuel Injector Assembly", "P0300,P0171,P0201", "2018 Toyota Camry", 2, 189.00, "A-02"),
    ("CAT-CONV-17410", "OEM Catalytic Converter Manifold", "P0420", "2018 Toyota Camry", 1, 685.00, "E-01"),
]

mcp = MCPServer("automotive-parts-inventory")

def _get_connection() -> sqlite3.Connection:
    """Opens SQLite connection and ensures schema + seed inventory exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn

def _init_db(conn: sqlite3.Connection) -> None:
    """Creates inventory & order tables and seeds OEM sample parts on first run."""
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS parts (
            part_number TEXT PRIMARY KEY,
            part_name TEXT NOT NULL,
            dtc_tags TEXT NOT NULL,
            compatible_vehicles TEXT NOT NULL,
            stock_qty INTEGER NOT NULL,
            unit_price_usd REAL NOT NULL,
            warehouse_bin TEXT NOT NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS purchase_orders (
            order_id INTEGER PRIMARY KEY AUTOINCREMENT,
            part_number TEXT NOT NULL,
            part_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            total_cost_usd REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cursor.execute("SELECT COUNT(*) FROM parts")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            """
            INSERT INTO parts (part_number, part_name, dtc_tags, compatible_vehicles, stock_qty, unit_price_usd, warehouse_bin)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            SEED_PARTS,
        )
    conn.commit()

@mcp.tool()
def check_parts_inventory(query: str) -> str:
    """
    Search shop SQLite inventory by DTC code (e.g. 'P0300', 'P0113') or part keyword (e.g. 'MAF', 'Coil').
    Returns stock availability, unit price, bin location, and HITL approval flags.
    """
    search_term = f"%{query.strip()}%"
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT part_number, part_name, dtc_tags, compatible_vehicles, stock_qty, unit_price_usd, warehouse_bin
            FROM parts
            WHERE UPPER(part_name) LIKE UPPER(?)
               OR UPPER(part_number) LIKE UPPER(?)
               OR UPPER(dtc_tags) LIKE UPPER(?)
            ORDER BY unit_price_usd DESC
            """,
            (search_term, search_term, search_term),
        ).fetchall()

    matches: List[Dict[str, Any]] = []
    for r in rows:
        in_stock = r["stock_qty"] > 0
        requires_approval = (r["unit_price_usd"] >= HITL_COST_THRESHOLD_USD) or (not in_stock)
        matches.append(
            {
                "part_number": r["part_number"],
                "part_name": r["part_name"],
                "dtc_tags": r["dtc_tags"],
                "compatible_vehicles": r["compatible_vehicles"],
                "stock_qty": r["stock_qty"],
                "in_stock": in_stock,
                "unit_price_usd": r["unit_price_usd"],
                "warehouse_bin": r["warehouse_bin"],
                "requires_hitl_approval": requires_approval,
            }
        )

    return json.dumps(
        {
            "query": query,
            "match_count": len(matches),
            "matches": matches,
        }
    )

@mcp.tool()
def reserve_part_order(part_number: str, quantity: int = 1) -> str:
    """
    Reserve an OEM part from shop inventory or place a supplier backorder.
    Should only be executed after technician HITL authorization for high-value or out-of-stock items.
    """
    if quantity <= 0:
        return json.dumps({"success": False, "error": "Quantity must be >= 1."})

    with _get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM parts WHERE UPPER(part_number) = UPPER(?)",
            (part_number.strip(),),
        ).fetchone()

        if not row:
            return json.dumps(
                {"success": False, "error": f"Part number '{part_number}' not found in inventory."}
            )

        total_cost = round(row["unit_price_usd"] * quantity, 2)
        timestamp = datetime.now(timezone.utc).isoformat()

        if row["stock_qty"] >= quantity:
            new_qty = row["stock_qty"] - quantity
            conn.execute(
                "UPDATE parts SET stock_qty = ? WHERE part_number = ?",
                (new_qty, row["part_number"]),
            )
            order_status = "RESERVED_FROM_STOCK"
        else:
            new_qty = row["stock_qty"]
            order_status = "BACKORDER_PLACED"

        cursor = conn.execute(
            """
            INSERT INTO purchase_orders (part_number, part_name, quantity, total_cost_usd, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (row["part_number"], row["part_name"], quantity, total_cost, order_status, timestamp),
        )
        conn.commit()

        return json.dumps(
            {
                "success": True,
                "order_id": cursor.lastrowid,
                "part_number": row["part_number"],
                "part_name": row["part_name"],
                "quantity": quantity,
                "total_cost_usd": total_cost,
                "status": order_status,
                "remaining_stock": new_qty,
                "warehouse_bin": row["warehouse_bin"],
            }
        )

if __name__ == "__main__":
    mcp.run(transport="stdio")
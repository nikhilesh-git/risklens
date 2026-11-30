"""NetworkX customer-device-phone-address graph builder and entity resolution."""

from __future__ import annotations

from typing import Any

import networkx as nx
import pandas as pd


def build_entity_graph(
    customers_df: pd.DataFrame,
    transactions_df: pd.DataFrame | None = None,
) -> nx.Graph:
    """Build an undirected heterogeneous graph linking customers to devices, phones, and addresses."""
    g = nx.Graph()

    cust_nodes = [("cust:" + cid, {"node_type": "customer"}) for cid in customers_df["customer_id"]]
    g.add_nodes_from(cust_nodes)

    edges: list[tuple[str, str]] = []
    for cid, dev, phn, adr in zip(
        customers_df["customer_id"],
        customers_df["primary_device_hash"],
        customers_df["phone_hash"],
        customers_df["address_hash"],
        strict=True,
    ):
        cnode = f"cust:{cid}"
        edges.append((cnode, f"dev:{dev}"))
        edges.append((cnode, f"phn:{phn}"))
        edges.append((cnode, f"adr:{adr}"))

    if transactions_df is not None and len(transactions_df) > 0:
        # Add unique customer-device pairs observed in transactions
        tx_pairs = transactions_df[["customer_id", "device_id"]].drop_duplicates()
        for cid, dev in zip(tx_pairs["customer_id"], tx_pairs["device_id"], strict=True):
            edges.append((f"cust:{cid}", f"dev:{dev}"))

    g.add_edges_from(edges)
    return g


def extract_customer_graph_features(
    customers_df: pd.DataFrame,
    transactions_df: pd.DataFrame | None = None,
    ring_min_size: int = 3,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Resolve linked entities, detect connected-component fraud rings, and compute graph features."""
    g = build_entity_graph(customers_df, transactions_df)

    # Precompute neighbor-entity shared counts
    node_degree = dict(g.degree())

    comp_size_map: dict[str, int] = {}
    resolved_entity_map: dict[str, str] = {}
    detected_rings: list[dict[str, Any]] = []

    for comp_idx, comp in enumerate(nx.connected_components(g)):
        cust_members = [n for n in comp if n.startswith("cust:")]
        c_size = len(cust_members)
        if c_size == 0:
            continue
        entity_id = f"ent_{comp_idx:06d}"
        for cn in cust_members:
            cid = cn.removeprefix("cust:")
            comp_size_map[cid] = c_size
            resolved_entity_map[cid] = entity_id

        if c_size >= ring_min_size:
            shared_devs = [
                n.removeprefix("dev:") for n in comp if n.startswith("dev:") and node_degree[n] >= 2
            ]
            shared_phns = [
                n.removeprefix("phn:") for n in comp if n.startswith("phn:") and node_degree[n] >= 2
            ]
            shared_adrs = [
                n.removeprefix("adr:") for n in comp if n.startswith("adr:") and node_degree[n] >= 2
            ]
            detected_rings.append(
                {
                    "resolved_entity_id": entity_id,
                    "customer_count": c_size,
                    "shared_devices": len(shared_devs),
                    "shared_phones": len(shared_phns),
                    "shared_addresses": len(shared_adrs),
                    "sample_customer_ids": [c.removeprefix("cust:") for c in cust_members[:5]],
                }
            )

    detected_rings.sort(key=lambda r: r["customer_count"], reverse=True)

    rows: list[dict[str, Any]] = []
    for cid in customers_df["customer_id"]:
        cnode = f"cust:{cid}"
        neighbors = list(g.neighbors(cnode)) if cnode in g else []
        dev_shared = max((node_degree[n] - 1 for n in neighbors if n.startswith("dev:")), default=0)
        phn_shared = max((node_degree[n] - 1 for n in neighbors if n.startswith("phn:")), default=0)
        adr_shared = max((node_degree[n] - 1 for n in neighbors if n.startswith("adr:")), default=0)
        c_size = comp_size_map.get(cid, 1)
        rows.append(
            {
                "customer_id": cid,
                "resolved_entity_id": resolved_entity_map.get(cid, f"ent_iso_{cid}"),
                "graph_component_size": int(c_size),
                "graph_customer_degree": int(len(neighbors)),
                "graph_shared_device_count": int(max(0, dev_shared)),
                "graph_shared_phone_count": int(max(0, phn_shared)),
                "graph_shared_address_count": int(max(0, adr_shared)),
                "graph_is_ring_member": int(c_size >= ring_min_size),
            }
        )

    return pd.DataFrame(rows), detected_rings

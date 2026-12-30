#!/usr/bin/env python3
"""Fetch and export a task-relevant Drosophila sensorimotor connectome (5k-25k neurons).

Default source (`gcs`): downloads and caches official Janelia MaleCNS v1.0 flat-connectome
Arrow Feather tables from the public Google Cloud Storage bucket (no auth token required).

Optional source (`neuprint`): queries `male-cns:v1.0` via `neuprint-python`
(requires `NEUPRINT_APPLICATION_CREDENTIALS`).

Outputs gitignored CSVs into `data/`:
  - `data/neurons.csv`  (id,type,nt_type,side,role)
  - `data/synapses.csv` (pre_id,post_id,weight)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as pf
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "data"
DEFAULT_CACHE_DIR = DEFAULT_OUT_DIR / "cache"

GCS_BASE = (
    "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
)
ANN_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NT_FILE = "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather"

SENSORY_PATTERN = re.compile(r"^(LC4|LC6|LC10|LC16|LPLC)")
REWARD_PATTERN = re.compile(r"^(PAM|PPL)")

NT_NORMALIZE = {
    "acetylcholine": "ACH",
    "ach": "ACH",
    "gaba": "GABA",
    "glutamate": "GLUT",
    "glut": "GLUT",
    "glu": "GLUT",
    "dopamine": "DA",
    "da": "DA",
    "octopamine": "OA",
    "oa": "OA",
    "serotonin": "5HT",
    "5ht": "5HT",
    "histamine": "HIST",
}


def normalize_nt(val: object) -> str:
    if val is None or pd.isna(val):
        return "UNCLEAR"
    key = str(val).strip().lower()
    return NT_NORMALIZE.get(key, "UNCLEAR")


def normalize_side(soma_side: object, root_side: object) -> str:
    for raw in (soma_side, root_side):
        if raw is not None and not pd.isna(raw):
            s = str(raw).strip().upper()
            if s in ("L", "R", "M"):
                return s
    return ""


def download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] reusing {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
        if total and done != total:
            raise IOError(f"Incomplete download for {dest.name}: {done}/{total} bytes")
    tmp.replace(dest)
    print(f"[download] saved {dest.name} ({done / 1e6:.1f} MB)")
    return dest


def fetch_from_gcs(
    cache_dir: Path,
    min_weight: int,
    min_bridge_weight: int,
    max_bridge: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ann_path = download_if_missing(f"{GCS_BASE}/{ANN_FILE}", cache_dir / ANN_FILE)
    nt_path = download_if_missing(f"{GCS_BASE}/{NT_FILE}", cache_dir / NT_FILE)
    weights_path = download_if_missing(
        f"{GCS_BASE}/{WEIGHTS_FILE}", cache_dir / WEIGHTS_FILE
    )

    print("[load] reading MaleCNS v1.0 annotations & neurotransmitters...")
    ann = pf.read_feather(
        ann_path,
        columns=["bodyId", "type", "class", "superclass", "somaSide", "rootSide", "status"],
    )
    ann = ann[ann["status"] == "Traced"].copy()
    ann["type"] = ann["type"].fillna("").astype(str)

    # Assign core sensorimotor roles
    t = ann["type"]
    is_sensory = t.str.match(SENSORY_PATTERN)
    is_motor = ann["superclass"] == "descending_neuron"
    is_cx = ann["class"] == "CX"
    is_mb = (ann["class"] == "Kenyon_Cell") | t.str.startswith("MBON")
    is_reward = t.str.match(REWARD_PATTERN)

    ann["role"] = ""
    ann.loc[is_mb, "role"] = "mb"
    ann.loc[is_cx, "role"] = "cx"
    ann.loc[is_reward, "role"] = "reward"
    ann.loc[is_sensory, "role"] = "sensory"
    ann.loc[is_motor, "role"] = "motor"

    core_ids = set(ann.loc[ann["role"] != "", "bodyId"].astype("int64"))
    sensory_ids = set(ann.loc[ann["role"] == "sensory", "bodyId"].astype("int64"))
    target_ids = set(
        ann.loc[ann["role"].isin(["motor", "cx"]), "bodyId"].astype("int64")
    )
    cb_intrinsic_ids = set(
        ann.loc[
            (ann["superclass"] == "cb_intrinsic") & (ann["role"] == ""), "bodyId"
        ].astype("int64")
    )

    print(
        f"[select] core neurons={len(core_ids)} "
        f"(sensory={len(sensory_ids)}, motor={(ann['role']=='motor').sum()}, "
        f"cx={(ann['role']=='cx').sum()}, mb={(ann['role']=='mb').sum()}, "
        f"reward={(ann['role']=='reward').sum()})"
    )

    print("[load] reading connectome weights & finding 1-hop LC -> DN/CX bridges...")
    w_table = pf.read_table(weights_path, columns=["body_pre", "body_post", "weight"])
    w_table = w_table.filter(pc.greater_equal(w_table["weight"], min_weight))

    # Find cb_intrinsic neurons that bridge sensory -> target (motor/CX)
    if max_bridge > 0 and cb_intrinsic_ids:
        sensory_arr = pa.array(list(sensory_ids), type=pa.int64())
        target_arr = pa.array(list(target_ids), type=pa.int64())
        from_sensory = w_table.filter(
            pc.and_(
                pc.is_in(w_table["body_pre"], value_set=sensory_arr),
                pc.greater_equal(w_table["weight"], min_bridge_weight),
            )
        ).to_pandas()
        to_target = w_table.filter(
            pc.and_(
                pc.is_in(w_table["body_post"], value_set=target_arr),
                pc.greater_equal(w_table["weight"], min_bridge_weight),
            )
        ).to_pandas()

        in_w = from_sensory.groupby("body_post")["weight"].sum()
        out_w = to_target.groupby("body_pre")["weight"].sum()
        bridge_candidates = in_w.index.intersection(out_w.index).intersection(
            cb_intrinsic_ids
        )
        bridge_score = (in_w.loc[bridge_candidates] + out_w.loc[bridge_candidates]).sort_values(
            ascending=False
        )
        bridge_ids = set(bridge_score.head(max_bridge).index.astype("int64"))
        ann.loc[ann["bodyId"].isin(bridge_ids), "role"] = "bridge"
        print(
            f"[select] added {len(bridge_ids)} 1-hop sensory->DN/CX bridge interneurons "
            f"(candidates={len(bridge_candidates)})"
        )

    keep_df = ann[ann["role"] != ""].copy()
    keep_ids = list(keep_df["bodyId"].astype("int64"))

    # Join neurotransmitter predictions
    nt = pf.read_feather(nt_path, columns=["body", "consensus_nt"])
    nt = nt[nt["body"].isin(keep_ids)]
    nt_map = dict(zip(nt["body"].astype("int64"), nt["consensus_nt"]))

    neurons = pd.DataFrame(
        {
            "id": keep_df["bodyId"].astype("int64").astype(str),
            "type": keep_df["type"].where(keep_df["type"] != "", keep_df["role"].str.upper()),
            "nt_type": [normalize_nt(nt_map.get(bid)) for bid in keep_df["bodyId"]],
            "side": [
                normalize_side(s, r)
                for s, r in zip(keep_df["somaSide"], keep_df["rootSide"])
            ],
            "role": keep_df["role"],
        }
    )

    print("[filter] extracting induced subnetwork synapses...")
    keep_arr = pa.array(keep_ids, type=pa.int64())
    sub_w = w_table.filter(
        pc.and_(
            pc.is_in(w_table["body_pre"], value_set=keep_arr),
            pc.is_in(w_table["body_post"], value_set=keep_arr),
        )
    ).to_pandas()
    synapses = pd.DataFrame(
        {
            "pre_id": sub_w["body_pre"].astype("int64").astype(str),
            "post_id": sub_w["body_post"].astype("int64").astype(str),
            "weight": sub_w["weight"].astype("int64"),
        }
    )
    return neurons, synapses


def fetch_from_neuprint(min_weight: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    token = os.environ.get("NEUPRINT_APPLICATION_CREDENTIALS")
    if not token:
        raise RuntimeError(
            "NEUPRINT_APPLICATION_CREDENTIALS is not set. "
            "Use default `--source gcs` (no token needed) or export your neuPrint token."
        )
    from neuprint import Client, NeuronCriteria as NC, fetch_adjacencies, fetch_neurons

    client = Client("https://neuprint.janelia.org", dataset="male-cns:v1.0", token=token)
    print("[neuprint] querying male-cns:v1.0 LC/CX/MB/DN neurons...")
    criteria = NC(
        status="Traced",
        type=[
            "LC4",
            "LC6",
            "LC10.*",
            "LC16",
            "LPLC.*",
            "MBON.*",
            "PAM.*",
            "PPL.*",
            "DN.*",
            "MDN",
        ],
        regex=True,
    )
    n_df, _ = fetch_neurons(criteria, client=client)
    body_ids = n_df["bodyId"].astype("int64").tolist()
    _, conn_df = fetch_adjacencies(body_ids, body_ids, min_total_weight=min_weight, client=client)
    conn_agg = (
        conn_df.groupby(["bodyId_pre", "bodyId_post"], as_index=False)["weight"].sum()
    )

    nt_col = "consensusNt" if "consensusNt" in n_df.columns else "predictedNt"
    neurons = pd.DataFrame(
        {
            "id": n_df["bodyId"].astype("int64").astype(str),
            "type": n_df["type"].fillna("").astype(str),
            "nt_type": [normalize_nt(v) for v in n_df.get(nt_col, [])],
            "side": [
                normalize_side(s, r)
                for s, r in zip(
                    n_df.get("somaSide", [None] * len(n_df)),
                    n_df.get("rootSide", [None] * len(n_df)),
                )
            ],
            "role": "neuprint",
        }
    )
    synapses = pd.DataFrame(
        {
            "pre_id": conn_agg["bodyId_pre"].astype("int64").astype(str),
            "post_id": conn_agg["bodyId_post"].astype("int64").astype(str),
            "weight": conn_agg["weight"].astype("int64"),
        }
    )
    return neurons, synapses


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and export a MaleCNS v1.0 Drosophila sensorimotor subnetwork to CSV."
    )
    parser.add_argument(
        "--source",
        choices=["gcs", "neuprint"],
        default="gcs",
        help="Data source: public MaleCNS v1.0 GCS flat-connectome (default) or neuPrint API.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for exported neurons.csv and synapses.csv (default: data/).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Cache directory for downloaded feather tables (default: data/cache/).",
    )
    parser.add_argument(
        "--min-weight",
        type=int,
        default=5,
        help="Minimum synapse count to keep an edge (default: 5).",
    )
    parser.add_argument(
        "--min-bridge-weight",
        type=int,
        default=10,
        help="Minimum sensory->bridge and bridge->DN/CX synapse weight (default: 10).",
    )
    parser.add_argument(
        "--max-bridge",
        type=int,
        default=5000,
        help="Maximum number of 1-hop bridge interneurons to include (default: 5000).",
    )
    args = parser.parse_args()

    if args.source == "gcs":
        neurons, synapses = fetch_from_gcs(
            cache_dir=args.cache_dir,
            min_weight=args.min_weight,
            min_bridge_weight=args.min_bridge_weight,
            max_bridge=args.max_bridge,
        )
    else:
        neurons, synapses = fetch_from_neuprint(min_weight=args.min_weight)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_path = args.out_dir / "neurons.csv"
    s_path = args.out_dir / "synapses.csv"
    neurons.to_csv(n_path, index=False)
    synapses.to_csv(s_path, index=False)

    print(f"\nExported {len(neurons):,} neurons -> {n_path}")
    print(f"Exported {len(synapses):,} synapses -> {s_path}")
    print("Roles:", neurons["role"].value_counts().to_dict())
    print("NT types:", neurons["nt_type"].value_counts().to_dict())
    sens = neurons[neurons["role"] == "sensory"]
    mot = neurons[neurons["role"] == "motor"]
    if len(sens):
        print("Sensory L/R:", sens["side"].value_counts().to_dict())
    if len(mot):
        print("Motor   L/R:", mot["side"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())

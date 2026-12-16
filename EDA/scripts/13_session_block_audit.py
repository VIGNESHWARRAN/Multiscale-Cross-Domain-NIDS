import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from either EDA/ or EDA/scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CANONICAL_ATTACK_MAP,
    DATASETS,
    DEFAULT_CHUNK_SIZE,
    SOURCE_DATASETS,
    TABLES_DIR,
)

MAX_GAP_MS = 60_000     # Session break threshold (Finding 3)
PURGE_MS = 120_000      # Purge buffer matching NetFlow ~120s active timeout (Finding 7)


def audit_sessions(name: str) -> tuple[list[dict], list[dict]]:
    csv_path = DATASETS[name]["data"]
    print(f"\nAuditing capture sessions: {name} ...")

    ts_list, end_list, att_list = [], [], []
    for chunk in pd.read_csv(
        csv_path,
        usecols=["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "Attack"],
        chunksize=DEFAULT_CHUNK_SIZE,
        low_memory=False,
    ):
        s = pd.to_numeric(chunk["FLOW_START_MILLISECONDS"], errors="coerce")
        e = pd.to_numeric(chunk["FLOW_END_MILLISECONDS"], errors="coerce")
        valid = s.notna() & e.notna()
        ts_list.append(s[valid].to_numpy(dtype=np.int64))
        end_list.append(e[valid].to_numpy(dtype=np.int64))
        att_list.append(chunk.loc[valid, "Attack"].astype(str).str.strip().to_numpy())

    ts = np.concatenate(ts_list)
    ends = np.concatenate(end_list)
    att = np.concatenate(att_list)
    order = np.argsort(ts, kind="mergesort")
    ts, ends, att = ts[order], ends[order], att[order]

    # Identify active sessions separated by idle_gap > 60s
    running_max_end = np.maximum.accumulate(ends[:-1])
    is_new_sess = np.concatenate([[True], (ts[1:] - running_max_end) > MAX_GAP_MS])
    sess_id = np.cumsum(is_new_sess) - 1
    n_sessions = int(sess_id[-1] + 1)

    df = pd.DataFrame({"ts": ts, "sess_id": sess_id, "Attack": att})
    df["Attack"] = df["Attack"].astype("category")
    df["family"] = df["Attack"].astype(str).map(CANONICAL_ATTACK_MAP).astype("category")

    # 1. Session summary (focus on substantial sessions >= 1000 flows)
    sess_sizes = df.groupby("sess_id").size()
    big_sessions = int((sess_sizes >= 1_000).sum())

    # 2. Per-session 70/30 time-blocked split WITH 120s purge buffer around split boundary
    sess_min_t = df.groupby("sess_id")["ts"].transform("min").to_numpy()
    sess_max_t = df.groupby("sess_id")["ts"].transform("max").to_numpy()
    sess_dur = np.maximum(sess_max_t - sess_min_t, 1)
    cut_t = sess_min_t + (0.70 * sess_dur).astype(np.int64)

    # Only purge sessions long enough to hold a 120s buffer cleanly (>= 600s)
    long_sess = sess_dur >= 600_000
    split = np.full(len(df), "TRAIN", dtype=object)
    split[(ts >= cut_t) & (~long_sess)] = "VAL"
    split[long_sess & (ts >= cut_t - PURGE_MS // 2) & (ts <= cut_t + PURGE_MS // 2)] = "PURGE"
    split[long_sess & (ts > cut_t + PURGE_MS // 2)] = "VAL"
    df["split"] = split

    # Check class distribution under per-session blocked split
    class_rows = []
    for lbl, grp in df.groupby("Attack", observed=True):
        vc = grp["split"].value_counts()
        n_tr = int(vc.get("TRAIN", 0))
        n_pu = int(vc.get("PURGE", 0))
        n_va = int(vc.get("VAL", 0))
        tot = len(grp)
        n_sess_present = int(grp["sess_id"].nunique())
        status = "OK" if (n_tr > 0 and n_va > 0 and n_va / tot >= 0.05) else "NEEDS_PER_CLASS_BLOCK"
        class_rows.append(
            {
                "dataset": name,
                "Attack": str(lbl),
                "family": CANONICAL_ATTACK_MAP[str(lbl)],
                "total": tot,
                "n_sessions": n_sess_present,
                "train_flows": n_tr,
                "purge_flows": n_pu,
                "val_flows": n_va,
                "val_pct": round(100.0 * n_va / max(tot, 1), 1),
                "purge_pct": round(100.0 * n_pu / max(tot, 1), 2),
                "status": status,
            }
        )

    tot_pu = int((df["split"] == "PURGE").sum())
    tot_tr = int((df["split"] == "TRAIN").sum())
    tot_va = int((df["split"] == "VAL").sum())
    n_ok = sum(1 for r in class_rows if r["status"] == "OK")

    summary_row = [
        {
            "dataset": name,
            "total_flows": len(df),
            "total_sessions_gap60s": n_sessions,
            "sessions_ge_1000_flows": big_sessions,
            "train_pct": round(100.0 * tot_tr / len(df), 2),
            "purge_pct": round(100.0 * tot_pu / len(df), 2),
            "val_pct": round(100.0 * tot_va / len(df), 2),
            "classes_ok": f"{n_ok}/{len(class_rows)}",
        }
    ]
    print(f"  Sessions={n_sessions} (>=1k flows: {big_sessions}) | "
          f"Train={summary_row[0]['train_pct']}% Purge={summary_row[0]['purge_pct']}% Val={summary_row[0]['val_pct']}% | "
          f"Classes OK={n_ok}/{len(class_rows)}")
    return summary_row, class_rows


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print(f"CHECK #7: SESSION-BLOCK SPLIT AUDIT (gap>{MAX_GAP_MS//1000}s, purge={PURGE_MS//1000}s)")
    print("=" * 80)

    sum_rows, cls_rows = [], []
    for name in SOURCE_DATASETS:
        sr, cr = audit_sessions(name)
        sum_rows.extend(sr)
        cls_rows.extend(cr)

    df_s = pd.DataFrame(sum_rows)
    df_c = pd.DataFrame(cls_rows)

    p_s = TABLES_DIR / "session_block_summary.csv"
    p_c = TABLES_DIR / "session_block_per_class.csv"
    df_s.to_csv(p_s, index=False)
    df_c.to_csv(p_c, index=False)

    print("\n" + "=" * 80)
    print("SESSION-BLOCK SUMMARY")
    print(df_s.to_string(index=False))

    issues = df_c[df_c["status"] != "OK"]
    print(f"\nCLASSES STILL NEEDING ATTENTION ({len(issues)} / {len(df_c)}):")
    if len(issues) > 0:
        print(issues[["dataset", "Attack", "n_sessions", "train_flows", "val_flows", "val_pct", "status"]].to_string(index=False))
    else:
        print("  NONE — ALL CLASSES OK!")

    print(f"\nSaved: {p_s}")
    print(f"Saved: {p_c}")


if __name__ == "__main__":
    main()

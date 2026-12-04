"""Merge probe-labelled datasets (hardware_security_project cpl.data.probe_victims) into one
training directory. Every victim in them was MEASURED (proven by hit/miss or probed); no policy
is assumed anywhere, so the result is a policy-agnostic victim-labelled dataset for
cpl.train_hindsight --victim-labels.

Acceptance, from the measurements alone (no answer key):
  - robust-driver sources (meta "accept_rule": probes taken only from clean replays, streams
    measured twice): probe == proof on every validated stream, no unexpected stream status.
    Disturbed replays there were repeated, so non-zero prefix_mismatch totals are allowed.
  - older sources: every check must be zero (replay determinism, no probe answered by L1, no
    low-consistency probe, probe == proof, all streams done). A source that fails is refused
    unless named in --legacy-ok, and then its failed checks are recorded in meta as
    UNCERTIFIED; certify it later against an independent re-measurement of the same streams
    (--certify-against).

    python scripts/merge_probe_sets.py --out D_merged --src D_train1 D_train2 ... D_val1 D_val2
    python scripts/merge_probe_sets.py --certify-against OLD=NEW ...   (compare only, no merge)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["stream_id", "pool", "family", "accesses", "p_hit", "filled_way", "method", "split"]


def check(meta, name, legacy_ok):
    """Returns (kind, failed checks); raises if a source is not acceptable."""
    c = meta["checks"]; bad = []
    robust = "accept_rule" in meta
    if not robust:
        for k in ("prefix_mismatch", "probe_from_l1", "probe_low_consistency"):
            if c.get(k, 0):
                bad.append(f"{k}={c[k]}")
    if c.get("validated", 0) != c.get("validated_agree", 0):
        raise SystemExit(f"{name}: probe != proof on validated streams "
                         f"({c['validated_agree']}/{c['validated']}): the probe method itself failed")
    allowed = {"done", "replay_unreliable"} if robust else {"done"}
    if set(meta["status"]) - allowed:
        bad.append(f"status {meta['status']}")
    if bad and name not in legacy_ok and Path(name).name not in legacy_ok:
        raise SystemExit(f"{name}: measurement checks failed: {', '.join(bad)} (use --legacy-ok to accept "
                         f"it as UNCERTIFIED until --certify-against)")
    return ("robust" if robust else "legacy"), bad


def certify(pairs):
    """OLD=NEW: per stream, do two independent measurements give identical labels and victims?"""
    out = {}
    for pr in pairs:
        old, new = pr.split("=")
        a = pd.read_parquet(Path(old) / "samples.parquet").set_index("stream_id")
        b = pd.read_parquet(Path(new) / "samples.parquet").set_index("stream_id")
        both = a.index.intersection(b.index); same = []
        for sid in both:
            same.append(all(np.array_equal(np.asarray(a.at[sid, c]), np.asarray(b.at[sid, c]))
                            for c in ("full_accesses", "full_tier", "accesses", "p_hit", "filled_way")))
        same = np.array(same, bool)
        ev = lambda df, ids: int(sum(int((np.asarray(df.at[i, "method"]) > 0).sum()) for i in ids))
        out[Path(old).name] = {"against": Path(new).name, "old_streams": len(a), "new_streams": len(b),
                               "in_both": len(both), "identical": int(same.sum()),
                               "different": [str(x) for x in both[~same]],
                               "evictions_identical": ev(a, both[same]), "evictions_old": ev(a, a.index)}
        print(json.dumps(out[Path(old).name]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--legacy-ok", nargs="*", default=[], help="older sources to accept UNCERTIFIED")
    ap.add_argument("--certify-against", nargs="*", default=[], metavar="OLD=NEW")
    a = ap.parse_args()
    if a.certify_against:
        res = certify(a.certify_against)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        return
    dfs, metas, kinds = [], {}, {}
    for s in a.src:
        meta = json.loads((Path(s) / "meta.json").read_text())
        kinds[Path(s).name] = check(meta, s, a.legacy_ok)
        df = pd.read_parquet(Path(s) / "samples.parquet")
        if "family" not in df.columns:                          # the pilot predates --families
            df["family"] = "uniform"
        df["source"] = Path(s).name
        extra = [c for c in ("psel0", "psel", "ev_dn", "key_filled_way", "key_psel") if c in df.columns]
        dfs.append(df[COLS + extra + ["source"]]); metas[Path(s).name] = meta
    df = pd.concat(dfs, ignore_index=True)
    if df.stream_id.duplicated().any():
        raise SystemExit("duplicate stream ids across sources")
    W = {m["W"] for m in metas.values()}
    if len(W) != 1:
        raise SystemExit(f"sources disagree on W: {W}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    ev = lambda d: int(sum(int((np.asarray(m) > 0).sum()) for m in d.method))
    meta = {"generator": "scripts/merge_probe_sets.py", "MEASURED_VICTIMS": True, "W": W.pop(),
            "sources": {k: {"split": sorted(df[df.source == k].split.unique().tolist()), "set": m["set"],
                            "streams": int((df.source == k).sum()), "checks": m["checks"],
                            "driver": kinds[k][0], "UNCERTIFIED_failed_checks": kinds[k][1]}
                        for k, m in metas.items()},
            "splits": df.split.value_counts().to_dict(),
            "evictions": {sp: ev(df[df.split == sp]) for sp in df.split.unique()},
            "accesses": {sp: int(df[df.split == sp].accesses.map(len).sum()) for sp in df.split.unique()}}
    for k in ("psel_mid", "psel_max", "throttle_period"):       # adaptive data: must agree across sources
        vals = {m.get(k) for m in metas.values()}
        if vals != {None}:
            if len(vals) != 1:
                raise SystemExit(f"sources disagree on {k}: {vals}")
            meta[k] = vals.pop()
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

"""Run from the project root: python -m specmine.label_tables

Reproduces the paper's label-comparison numbers from the CSVs in data/labeled_data/:

  Table 1 (tab:llm-vs-provenance)  each LLM labeling run vs commit provenance
  Cohen's kappa                    agreement between LLM runs (Section 5.1 text)
  Table 2 (tab:blind-human)        human and LLM labels on the blind and informed sets
  Paired bootstrap                 human AUC minus each LLM run's AUC (Section 5.2 text)

The "ordinary paths only" columns need the spec_tool column from the SpecMine
metadata (data/data/spec_files.parquet, downloaded by notebooks/data_init.ipynb).
If that file is missing, those columns are skipped and everything else still runs.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

L = Path("data/labeled_data")
METADATA_PARQUET = Path("data/data/spec_files.parquet")

# Which CSV holds which run. Verified from the git history of ai-labeler.py and
# real_labels.csv: run 1 used the original short prompt, run 2 the prompt that
# asks for label 1 only when AI use is extremely likely, run 3 the category
# rubric prompt (the same rubric used for the Claude labels).
JUDGES = {
    "Claude (rubric prompt)": L / "claude_labels1.csv",
    "Gemini run 1 (simple prompt)": L / "gemini_labels1.csv",
    "Gemini run 2 (favor non-AI prompt)": L / "gemini_labels2.csv",
    "Gemini run 3 (rubric prompt)": L / "gemini_labels3.csv",
}
HUMAN = {"blind": L / "blind_batch.csv", "informed": L / "informed_batch.csv"}
# Same definition as provenance_cv.py.
GENERIC = {"adhoc_other", "docs_embedded", "root_bare", "specs_generic", "dot_specs"}
BOOT_CI = 2000
BOOT_PAIRED = 4000


def read_labels(path: Path) -> pd.DataFrame:
    """Read a label CSV, keep valid 0/1 labels with a confidence, one row per spec."""
    r = pd.read_csv(path, dtype=str, skipinitialspace=True)
    r.columns = r.columns.str.strip()
    r = r.apply(lambda s: s.str.strip())
    r = r.drop_duplicates("spec_id")
    r = r[r.label.isin(["0", "1"]) & r.confidence.notna()].copy()
    r["label"] = r.label.astype(int)
    conf = r.confidence.astype(float) / 100
    # Probability that the file is AI-assisted, as in Section 4.3.
    r["p_ai"] = np.where(r.label == 1, conf, 1 - conf)
    return r.set_index("spec_id")[["label", "p_ai"]]


def boot_ci(y, s, rng, n=BOOT_CI):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            v.append(roc_auc_score(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def paired_boot(y, s_a, s_b, rng, n=BOOT_PAIRED):
    """AUC(a) - AUC(b) on the same files: observed difference, 95% CI, one- and two-sided p.

    One-sided p is the share of resamples where a does not beat b.
    """
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    diffs = np.array(diffs)
    p_one = (diffs <= 0).mean()
    p_two = min(2 * min(p_one, (diffs >= 0).mean()), 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return roc_auc_score(y, s_a) - roc_auc_score(y, s_b), lo, hi, p_one, p_two


def pct(x) -> str:
    return f"{100 * x:.0f}%"


def score_block(ids, y, labelers, rng):
    """One row per labeler, scored on the specs in ids that every labeler has."""
    rows = []
    for name, lab in labelers.items():
        keep = np.isin(ids, lab.index)
        yy = y[keep]
        sub = lab.reindex(ids[keep])
        s, lbl = sub.p_ai.to_numpy(), sub.label.to_numpy()
        lo, hi = boot_ci(yy, s, rng)
        rows.append({
            "labeler": name,
            "n": int(keep.sum()),
            "AUC": round(roc_auc_score(yy, s), 2),
            "95% CI": f"{lo:.2f}-{hi:.2f}",
            "Bal.": round(balanced_accuracy_score(yy, lbl), 2),
            "AI: direct / none": f"{pct(lbl[yy == 1].mean())} / {pct(lbl[yy == 0].mean())}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    rng = np.random.default_rng(0)

    ev = pd.read_csv(L / "provenance_evidence.csv", dtype=str).fillna("")
    ev = ev.set_index("spec_id")
    judges = {name: read_labels(p) for name, p in JUDGES.items()}

    spec_tool = None
    if METADATA_PARQUET.is_file():
        meta = pd.read_parquet(METADATA_PARQUET, columns=["file_url_sha16", "spec_tool"])
        spec_tool = meta.drop_duplicates("file_url_sha16").set_index("file_url_sha16").spec_tool
    else:
        print(f"[note] {METADATA_PARQUET} not found: skipping the ordinary-paths columns.\n")

    # ---------------- Table 1 ----------------
    print("=" * 70)
    print("TABLE 1: LLM labeling runs vs commit provenance (tab:llm-vs-provenance)")
    print("=" * 70)
    rows = []
    for name, lab in judges.items():
        m = lab.join(ev.evidence_level, how="inner")
        rows.append({
            "Labeling run": name,
            "Specs": len(m),
            "Labeled AI": pct(m.label.mean()),
            "Not labeled AI": pct(1 - m.label.mean()),
            "AI: direct": pct(m.label[m.evidence_level == "direct"].mean()),
            "AI: none": pct(m.label[m.evidence_level == "none"].mean()),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    counts = ev.evidence_level.value_counts()
    print(f"\nProvenance: {len(ev)} specs; direct {counts.get('direct', 0)}, "
          f"tool {counts.get('tool', 0)}, none {counts.get('none', 0)}")

    # ---------------- Kappa ----------------
    print("\nCohen's kappa between LLM runs, on specs labeled by both.")
    print("'sample' = the 335-spec sample; 'all rows' also counts extra rows some")
    print("label CSVs have for specs outside the sample.")
    for a, b in itertools.combinations(judges, 2):
        both = judges[a].index.intersection(judges[b].index)
        out = []
        for tag, shared in (("sample", both.intersection(ev.index)), ("all rows", both)):
            k = cohen_kappa_score(judges[a].label[shared], judges[b].label[shared])
            out.append(f"{tag}: {k:.2f} (n={len(shared)})")
        print(f"  {a} vs {b}: " + "; ".join(out))

    # ---------------- Table 2 ----------------
    print("\n" + "=" * 70)
    print("TABLE 2: human labels and LLM judges on the same files (tab:blind-human)")
    print("=" * 70)
    for setting, path in HUMAN.items():
        human = read_labels(path)
        ids = np.array([s for s in human.index
                        if ev.evidence_level.get(s) in ("direct", "none")])
        y = (ev.evidence_level.reindex(ids) == "direct").astype(int).to_numpy()
        labelers = {f"Human, {setting}": human, **judges}
        print(f"\n{setting.upper()} set: {len(human)} labeled, {len(ids)} with direct or no "
              f"evidence ({y.sum()} direct, {len(y) - y.sum()} none)")
        print("-- All direct and no-evidence files")
        print(score_block(ids, y, labelers, rng).to_string(index=False))

        if spec_tool is not None:
            mask = spec_tool.reindex(ids).isin(GENERIC).to_numpy()
            print(f"-- Ordinary paths only (n = {mask.sum()})")
            out = score_block(ids[mask], y[mask], labelers, rng)
            print(out.drop(columns="AI: direct / none").to_string(index=False))

        # Paired bootstrap: human minus each LLM run (reported for the blind set).
        if setting == "blind":
            subsets = [("all files", np.ones(len(ids), bool))]
            if spec_tool is not None:
                subsets.append(("ordinary paths", spec_tool.reindex(ids).isin(GENERIC).to_numpy()))
            for label, mask in subsets:
                print(f"-- Paired bootstrap, human AUC minus LLM AUC ({label})")
                for name, lab in judges.items():
                    keep = mask & np.isin(ids, lab.index)
                    ii, yy = ids[keep], y[keep]
                    d, lo, hi, p1, p2 = paired_boot(yy, human.p_ai.reindex(ii).to_numpy(),
                                               lab.p_ai.reindex(ii).to_numpy(), rng)
                    print(f"  vs {name}: diff {d:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}), "
                          f"p one-sided {p1:.3f}, two-sided {p2:.3f}, n = {keep.sum()}")

        conf = human.p_ai.where(human.label == 1, 1 - human.p_ai) * 100
        print(f"-- Human {setting} confidence: min {conf.min():.0f}, "
              f"{(human.label == 0).sum()} labeled not AI, {(human.label == 1).sum()} labeled AI")


if __name__ == "__main__":
    main()

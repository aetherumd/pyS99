"""
Scan a directory tree for star-formation log files, validate each one, and plot
cumulative + per-event star formation up to a target redshift.

Usage (script):   python scan_logsfc.py ROOT --z-target 12.17
Usage (notebook): from scan_logsfc import scan; summary = scan(ROOT, z_target=12.17)

Assumed format (same as your np.loadtxt call): whitespace-separated numeric rows,
column 2 = redshift, column 7 = mass [Msun]. Header/comment lines are skipped.
"""
import os, csv, argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

Z_COL, M_COL = 2, 7


class LogFormatError(Exception):
    """File is not a usable star-formation log."""


def parse_log(path):
    """Return (data[N, ncol], n_skipped). Keeps only rows with the dominant column count."""
    rows, n_skipped = [], 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                rows.append([float(t) for t in s.split()])
            except ValueError:
                n_skipped += 1                       # header or junk line
    if not rows:
        raise LogFormatError("no numeric rows (binary/text/empty file?)")
    ncol = Counter(len(r) for r in rows).most_common(1)[0][0]
    data = [r for r in rows if len(r) == ncol]
    n_skipped += len(rows) - len(data)
    if ncol <= M_COL:
        raise LogFormatError(f"only {ncol} columns, need at least {M_COL + 1}")
    return np.array(data), n_skipped


def validate(z, m, z_target, n_skipped):
    """Return (z_kept, m_kept, warnings). Raises LogFormatError for fatal problems."""
    warn = []
    if n_skipped:
        warn.append(f"{n_skipped} non-numeric/odd-width lines skipped")

    good = np.isfinite(z) & np.isfinite(m)
    if (~good).any():
        warn.append(f"{(~good).sum()} NaN/inf rows dropped")
    z, m = z[good], m[good]
    if len(z) == 0:
        raise LogFormatError("no finite rows")

    if z.min() < 0 or z.max() > 40:
        warn.append(f"z range [{z.min():.2f}, {z.max():.2f}] implausible (wrong column?)")
    if (m <= 0).any():
        warn.append(f"{(m <= 0).sum()} non-positive masses")
    if len(z) > 2 and np.mean(np.diff(z) > 0) > 0.05:
        warn.append("z not monotonically decreasing (file not chronological?)")

    keep = z >= z_target
    if keep.sum() == 0:
        raise LogFormatError(f"no entries at z >= {z_target} (min z in file = {z.min():.2f})")
    z, m = z[keep], m[keep]

    if len(z) < 3:
        warn.append(f"only {len(z)} entries above target")
    if z.min() > z_target + 0.5:
        warn.append(f"log stops at z={z.min():.2f}, before target z={z_target} (incomplete run?)")
    if len(z) > 5 and m.max() / m.sum() > 0.9:
        warn.append("one entry holds >90% of the mass")
    if not (1 <= m.sum() <= 1e11):
        warn.append(f"total mass {m.sum():.3g} Msun looks implausible")
    return z, m, warn


def plot_one(label, z, m, z_target, warnings, out_png, sim=None, show=False):
    o = np.argsort(-z)                                # high z -> low z
    zs, ms = z[o], m[o]
    M = np.cumsum(ms)
    bad = bool(warnings)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=120)
    ax[0].step(zs, M, where="post", label="log")
    if sim is not None:
        ax[0].step(sim[0], sim[1], where="post", label="sim")
        ax[0].legend(loc="best")
    ax[0].set_ylabel(r"Cumulative mass formed [M$_\odot$]")
    if (M > 0).all():
        ax[0].set_yscale("log")

    ax[1].scatter(zs, ms, s=8)
    ax[1].set_ylabel(r"Mass per log entry [M$_\odot$]")
    if (ms > 0).all():
        ax[1].set_yscale("log")

    for a in ax:
        a.set_xlim(zs.max() + 0.5, z_target - 0.5)    # descending z, no invert hack
        a.set_xlabel("Redshift")
        a.axvline(z_target, c="k", ls=":", lw=0.8)
        if bad:
            for sp in a.spines.values():
                sp.set_edgecolor("red"); sp.set_linewidth(2)

    fig.suptitle(f"{label}   (N={len(zs)}, total={M[-1]:.3g} Msun)",
                 fontsize=9, color="red" if bad else "black")
    if bad:
        fig.text(0.01, 0.01, "WARNING: " + "; ".join(warnings), color="red", fontsize=7, va="bottom")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(out_png)
    if show:
        plt.show()
    plt.close(fig)


def find_files(root, name_regex=None):
    import re
    rx = re.compile(name_regex) if name_regex else None
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            if rx is None or rx.search(p.name):
                yield p


def scan(root, z_target=12.17, out_dir="logsfc_plots", name_regex=None, show=False, sim=None):
    """
    root       : directory to search recursively
    z_target   : plot log entries with z >= z_target (e.g. ds.current_redshift)
    name_regex : optionally restrict by file name, e.g. r"^logSFC" or r"^logSFC(?!.*1Dprof)"
    sim        : optional (z_array, cumulative_mass_array) to overlay on every plot
    """
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results, ok_curves = [], []

    for p in find_files(root, name_regex):
        rel = str(p.relative_to(root))
        rec = dict(file=rel, status="", n=0, total_mass=np.nan, notes="")
        try:
            data, n_skipped = parse_log(p)
            z, m, warn = validate(data[:, Z_COL], data[:, M_COL], z_target, n_skipped)
            png = out_dir / (rel.replace(os.sep, "__") + ".png")
            plot_one(rel, z, m, z_target, warn, png, sim=sim, show=show)
            rec.update(status="WARN" if warn else "OK", n=len(z), total_mass=m.sum(),
                       notes="; ".join(warn))
            ok_curves.append((rel, z, m))
        except LogFormatError as e:
            rec.update(status="FAIL", notes=str(e))
        except Exception as e:                        # never let one bad file stop the scan
            rec.update(status="FAIL", notes=f"{type(e).__name__}: {e}")
        results.append(rec)
        print(f"[{rec['status']:4s}] {rel:55s} N={rec['n']:<6d} {rec['notes']}")

    # overlay of everything that parsed, for quick run-to-run comparison
    if ok_curves:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
        for rel, z, m in ok_curves:
            o = np.argsort(-z)
            ax.step(z[o], np.cumsum(m[o]), where="post", lw=1, label=rel)
        ax.set_yscale("log")
        ax.set_xlim(max(c[1].max() for c in ok_curves) + 0.5, z_target - 0.5)
        ax.set_xlabel("Redshift"); ax.set_ylabel(r"Cumulative mass formed [M$_\odot$]")
        ax.legend(fontsize=5, ncol=2)
        fig.tight_layout(); fig.savefig(out_dir / "_overlay_all.png"); plt.close(fig)

    with open(out_dir / "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "status", "n", "total_mass", "notes"])
        w.writeheader(); w.writerows(results)

    c = Counter(r["status"] for r in results)
    print(f"\n{len(results)} files: {c['OK']} OK, {c['WARN']} WARN, {c['FAIL']} FAIL -> {out_dir}/")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--z-target", type=float, default=12.17)
    ap.add_argument("--out-dir", default="/Users/lamoreau/pyS99/pyS99/graphs/logsfc_plots")
    ap.add_argument("--name-regex", default=None)
    a = ap.parse_args()
    scan(a.root, a.z_target, a.out_dir, a.name_regex)
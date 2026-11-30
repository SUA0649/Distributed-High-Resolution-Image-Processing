#!/usr/bin/env python3
"""Batch-benchmark Sequential vs Hybrid (MPI+OpenMP) across a BMP dataset."""

import argparse
import csv
import re
import statistics
import struct
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

FILTER_ORDER = ["gaussian", "sharpen", "sobel"]
FILTER_LABELS = {
    "gaussian": "Gaussian Blur",
    "sharpen": "Image Sharpening",
    "sobel": "Sobel Edge Detection",
}

RE_SEQ = re.compile(r"Time taken of .+ \(Sequential\):\s*([0-9.]+)\s*s")
RE_PAR = re.compile(r"Time taken of .+ \(Parallel\):\s*([0-9.]+)\s*s")
RE_DIFF = re.compile(r"Time difference:\s*([-0-9.]+)\s*s")
RE_PCT = re.compile(r"Total increase with parallel:\s*([-0-9.]+)%\s*\(([0-9.]+)x speedup\)")


def read_bmp_dims(path: Path) -> tuple[int, int]:
    with open(path, "rb") as f:
        hdr = f.read(54)
    w, h = struct.unpack("<ii", hdr[18:26])
    return w, abs(h)


def run_compare(
    binary: Path,
    np_count: int,
    image_path: Path,
    filter_name: str,
    out_path: Path,
    param: str | None,
) -> dict:
    cmd = [
        "mpirun",
        "-np",
        str(np_count),
        str(binary),
        "compare",
        filter_name,
        str(image_path),
        str(out_path),
    ]
    if param is not None:
        cmd.append(param)

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}\n{proc.stdout}"
        )

    out = proc.stdout
    m_seq = RE_SEQ.search(out)
    m_par = RE_PAR.search(out)
    m_diff = RE_DIFF.search(out)
    m_pct = RE_PCT.search(out)
    if not (m_seq and m_par and m_diff and m_pct):
        raise RuntimeError(f"Could not parse compare output for {image_path.name} ({filter_name}):\n{out}")

    return {
        "seq_s": float(m_seq.group(1)),
        "par_s": float(m_par.group(1)),
        "diff_s": float(m_diff.group(1)),
        "pct_improvement": float(m_pct.group(1)),
        "speedup": float(m_pct.group(2)),
    }


def aggregate_group(grp: list[dict]) -> dict:
    tot_seq = sum(r["seq_s"] for r in grp)
    tot_par = sum(r["par_s"] for r in grp)
    tot_diff = tot_seq - tot_par
    collective_pct = ((tot_diff / tot_seq) * 100.0) if tot_seq > 0 else 0.0
    collective_speedup = (tot_seq / tot_par) if tot_par > 0 else 0.0
    avg_pct = statistics.mean(r["pct_improvement"] for r in grp)
    avg_speedup = statistics.mean(r["speedup"] for r in grp)
    return {
        "num_images": len(grp),
        "total_seq_s": round(tot_seq, 4),
        "total_par_s": round(tot_par, 4),
        "total_saved_s": round(tot_diff, 4),
        "collective_pct": round(collective_pct, 2),
        "collective_speedup": round(collective_speedup, 2),
        "avg_pct": round(avg_pct, 2),
        "avg_speedup": round(avg_speedup, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run collective --compare benchmarks across all BMPs in dataset/."
    )
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Dataset directory (default: dataset/)")
    parser.add_argument("--binary", type=Path, default=Path("build/hybrid"), help="Path to hybrid executable")
    parser.add_argument("--np", type=int, default=4, help="MPI process count (default: 4)")
    parser.add_argument(
        "--filters",
        nargs="+",
        choices=FILTER_ORDER,
        default=FILTER_ORDER,
        help="Filters to benchmark (default: gaussian sharpen sobel)",
    )
    parser.add_argument("--gaussian-sigma", type=str, default="2.0", help="Sigma for gaussian (default: 2.0)")
    parser.add_argument("--sharpen-strength", type=str, default="1.0", help="Strength for sharpen (default: 1.0)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory to write CSV and Markdown summaries (default: benchmark_results/)",
    )
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"Error: binary not found at {args.binary}. Build first with: cmake --build build --target hybrid")
        return 1

    images = sorted(p for p in args.dataset.glob("*.bmp") if p.is_file())
    if not images:
        print(f"No .bmp files found in {args.dataset}. Run scripts/prepare_dataset.py first.")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = args.out_dir / "per_image_results.csv"
    fieldnames = [
        "image",
        "resolution",
        "width",
        "height",
        "megapixels",
        "size_mb",
        "filter",
        "seq_s",
        "par_s",
        "diff_s",
        "pct_improvement",
        "speedup",
    ]
    rows = []

    with open(per_image_csv, "w", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()
        csv_f.flush()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "out.bmp"
            total_runs = len(images) * len(args.filters)
            run_idx = 0

            for img in images:
                w, h = read_bmp_dims(img)
                res_label = f"{w}x{h}"
                mpix = (w * h) / 1_000_000.0
                size_mb = img.stat().st_size / (1024 * 1024)

                for flt in args.filters:
                    run_idx += 1
                    param = None
                    if flt == "gaussian":
                        param = args.gaussian_sigma
                    elif flt == "sharpen":
                        param = args.sharpen_strength

                    res = run_compare(args.binary, args.np, img, flt, tmp_out, param)
                    print(
                        f"[{run_idx}/{total_runs}] {img.name} ({res_label}) | {flt} | "
                        f"Seq={res['seq_s']:.4f}s Par={res['par_s']:.4f}s "
                        f"({res['pct_improvement']:.2f}%, {res['speedup']:.2f}x)",
                        flush=True,
                    )

                    row = {
                        "image": img.name,
                        "resolution": res_label,
                        "width": w,
                        "height": h,
                        "megapixels": round(mpix, 3),
                        "size_mb": round(size_mb, 2),
                        "filter": flt,
                        "seq_s": res["seq_s"],
                        "par_s": res["par_s"],
                        "diff_s": res["diff_s"],
                        "pct_improvement": res["pct_improvement"],
                        "speedup": res["speedup"],
                    }
                    rows.append(row)
                    writer.writerow(row)
                    csv_f.flush()

    grouped = defaultdict(list)
    grouped_res = defaultdict(list)
    for r in rows:
        grouped[r["filter"]].append(r)
        grouped_res[(r["width"], r["height"], r["resolution"], r["filter"])].append(r)

    summary_rows = []
    for flt in args.filters:
        agg = aggregate_group(grouped[flt])
        summary_rows.append({"filter": flt, "label": FILTER_LABELS[flt], **agg})

    res_rows = []
    for (w, h, res_label, flt), grp in sorted(
        grouped_res.items(), key=lambda item: (item[0][0] * item[0][1], FILTER_ORDER.index(item[0][3]))
    ):
        agg = aggregate_group(grp)
        res_rows.append({"resolution": res_label, "filter": flt, "label": FILTER_LABELS[flt], **agg})

    all_agg = aggregate_group(rows)

    summary_csv = args.out_dir / "summary.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    res_csv = args.out_dir / "summary_by_resolution.csv"
    with open(res_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()))
        writer.writeheader()
        writer.writerows(res_rows)

    summary_md = args.out_dir / "summary.md"
    md_lines = [
        f"# Collective Dataset Benchmark Summary (`np={args.np}`, `{len(images)}` images)\n",
        "## Per-Operator Collective Results\n",
        "| Operator | Images | Total Seq. Time (s) | Total Parallel Time (s) | Time Saved (s) | Collective Improvement | Collective Speedup | Mean Speedup |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summary_rows:
        md_lines.append(
            f"| **{s['label']}** | {s['num_images']} | `{s['total_seq_s']:.4f}` | `{s['total_par_s']:.4f}` | "
            f"`{s['total_saved_s']:.4f}` | `{s['collective_pct']:.2f}%` | `{s['collective_speedup']:.2f}x` | `{s['avg_speedup']:.2f}x` |"
        )
    md_lines.append(
        f"| **Overall (All Operators)** | {len(images)} | `{all_agg['total_seq_s']:.4f}` | `{all_agg['total_par_s']:.4f}` | "
        f"`{all_agg['total_saved_s']:.4f}` | `{all_agg['collective_pct']:.2f}%` | `{all_agg['collective_speedup']:.2f}x` | — |"
    )

    md_lines.extend([
        "\n## Breakdown by Resolution Tier\n",
        "| Resolution | Operator | Images | Total Seq. Time (s) | Total Parallel Time (s) | Time Saved (s) | Collective Improvement | Collective Speedup |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in res_rows:
        md_lines.append(
            f"| `{r['resolution']}` | {r['label']} | {r['num_images']} | `{r['total_seq_s']:.4f}` | `{r['total_par_s']:.4f}` | "
            f"`{r['total_saved_s']:.4f}` | `{r['collective_pct']:.2f}%` | `{r['collective_speedup']:.2f}x` |"
        )

    summary_md.write_text("\n".join(md_lines) + "\n")

    print(f"\nSaved:\n  - {per_image_csv}\n  - {summary_csv}\n  - {res_csv}\n  - {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

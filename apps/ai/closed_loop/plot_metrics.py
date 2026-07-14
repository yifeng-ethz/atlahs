"""Render closed-loop request TTFT and TTOT as a standalone SVG."""

from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
from pathlib import Path
from typing import Any


def read_metrics(path: Path) -> list[dict[str, Any]]:
    """Load completed request rows from the executor metrics CSV."""

    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as csv_file:
        for row in csv.DictReader(csv_file):
            if row["completed"].lower() != "true":
                continue
            rows.append(
                {
                    **row,
                    "ttft_s": float(row["ttft_s"]),
                    "ttot_s": float(row["ttot_s"]),
                }
            )
    if not rows:
        raise ValueError(f"no completed request metrics in {path}")
    return rows


def aggregate_metrics(
    rows: list[dict[str, Any]],
    group_by: str,
    *,
    allow_exploratory_comparison: bool = False,
) -> list[dict[str, Any]]:
    """Average completed requests by an explicit comparison column."""

    if group_by == "backend":
        ineligible = [
            row for row in rows if not _as_bool(row.get("comparison_eligible", False))
        ]
        if ineligible and not allow_exploratory_comparison:
            raise ValueError(
                "backend comparison is scientifically ineligible; pass "
                "--allow-exploratory-comparison to render a visibly marked plot"
            )
        backends = {str(row.get("backend", "unspecified")) for row in rows}
        if len(backends) > 1:
            comparison_keys = {
                str(row.get("comparison_key_sha256", "")) for row in rows
            }
            if "" in comparison_keys or len(comparison_keys) != 1:
                raise ValueError(
                    "backend metrics do not share one comparison_key_sha256; "
                    "exploratory rendering cannot override mismatched inputs"
                )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if group_by not in row:
            raise ValueError(f"metrics row has no {group_by!r} column")
        grouped.setdefault(str(row[group_by]), []).append(row)
    return [
        {
            "request_id": label,
            "request_count": len(group_rows),
            "ttft_s": statistics.fmean(row["ttft_s"] for row in group_rows),
            "ttot_s": statistics.fmean(row["ttot_s"] for row in group_rows),
            "latency_basis": _single_value(group_rows, "latency_basis"),
            "latency_scope": _single_value(group_rows, "latency_scope"),
            "comparison_eligible": all(
                _as_bool(row.get("comparison_eligible", False)) for row in group_rows
            ),
            "comparison_status": (
                "eligible"
                if all(
                    _as_bool(row.get("comparison_eligible", False))
                    for row in group_rows
                )
                else "exploratory-non-comparable"
            ),
            "comparison_key_sha256": _single_value(group_rows, "comparison_key_sha256"),
        }
        for label, group_rows in grouped.items()
    ]


def _single_value(rows: list[dict[str, Any]], key: str) -> str:
    values = {str(row.get(key, "unspecified")) for row in rows}
    if len(values) != 1:
        raise ValueError(f"metrics mix multiple {key} values: {sorted(values)}")
    return values.pop()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def render_svg(rows: list[dict[str, Any]], output: Path) -> None:
    """Write a grouped TTFT/TTOT bar chart without plotting dependencies."""

    width = 960
    height = 560
    margin_left = 90
    margin_right = 35
    margin_top = 75
    margin_bottom = 110
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    maximum_seconds = max(row["ttot_s"] for row in rows)
    if maximum_seconds < 1e-3:
        display_scale, unit = 1e6, "microseconds"
    elif maximum_seconds < 1.0:
        display_scale, unit = 1e3, "milliseconds"
    else:
        display_scale, unit = 1.0, "seconds"
    maximum = maximum_seconds * display_scale * 1.12
    maximum = maximum if maximum > 0 else 1.0
    group_width = plot_width / len(rows)
    bar_width = min(48.0, group_width * 0.32)

    latency_basis = html.escape(_single_value(rows, "latency_basis"))
    latency_scope = html.escape(_single_value(rows, "latency_scope"))
    comparison_eligible = all(
        _as_bool(row.get("comparison_eligible", False)) for row in rows
    )
    comparison_note = (
        ""
        if comparison_eligible
        else "; EXPLORATORY—NOT ELIGIBLE FOR BACKEND COMPARISON"
    )
    subtitle = f"{latency_basis}; scope: {latency_scope}{comparison_note}"
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        '<text x="90" y="38" font-family="sans-serif" font-size="24" '
        'font-weight="700" fill="#172554">Closed-loop vLLM + HTSim latency</text>',
        '<text x="90" y="61" font-family="sans-serif" font-size="13" '
        f'fill="#475569">{subtitle}</text>',
    ]
    for tick in range(6):
        value = maximum * tick / 5
        y = margin_top + plot_height - (value / maximum) * plot_height
        elements.extend(
            [
                f'<line x1="{margin_left}" y1="{y:.1f}" '
                f'x2="{width - margin_right}" y2="{y:.1f}" '
                'stroke="#d9e0e8" stroke-width="1"/>',
                f'<text x="{margin_left - 12}" y="{y + 4:.1f}" '
                'text-anchor="end" font-family="sans-serif" font-size="12" '
                f'fill="#64748b">{value:.2f}</text>',
            ]
        )
    elements.append(
        f'<text x="23" y="{margin_top + plot_height / 2:.1f}" '
        'transform="rotate(-90 23 262)" text-anchor="middle" '
        'font-family="sans-serif" font-size="13" '
        f'fill="#334155">{unit}</text>'
    )

    colors = {"ttft_s": "#0f766e", "ttot_s": "#e76f51"}
    for index, row in enumerate(rows):
        center = margin_left + group_width * (index + 0.5)
        for offset, key in ((-0.55, "ttft_s"), (0.55, "ttot_s")):
            value = row[key] * display_scale
            bar_height = (value / maximum) * plot_height
            x = center + offset * bar_width - bar_width / 2
            y = margin_top + plot_height - bar_height
            elements.extend(
                [
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                    f'height="{bar_height:.1f}" rx="4" fill="{colors[key]}"/>',
                    f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" '
                    'text-anchor="middle" font-family="sans-serif" '
                    f'font-size="11" fill="#334155">{value:.2f}</text>',
                ]
            )
        request_id = html.escape(str(row["request_id"]))
        elements.append(
            f'<text x="{center:.1f}" y="{margin_top + plot_height + 23}" '
            'text-anchor="middle" font-family="sans-serif" font-size="11" '
            f'fill="#334155">{request_id}</text>'
        )

    legend_y = height - 45
    elements.extend(
        [
            f'<rect x="{margin_left}" y="{legend_y - 12}" width="14" '
            'height="14" rx="2" fill="#0f766e"/>',
            f'<text x="{margin_left + 22}" y="{legend_y}" '
            'font-family="sans-serif" font-size="13" fill="#334155">TTFT</text>',
            f'<rect x="{margin_left + 95}" y="{legend_y - 12}" width="14" '
            'height="14" rx="2" fill="#e76f51"/>',
            f'<text x="{margin_left + 117}" y="{legend_y}" '
            'font-family="sans-serif" font-size="13" fill="#334155">TTOT</text>',
            "</svg>",
        ]
    )
    output.write_text("\n".join(elements) + "\n", encoding="utf-8")


def main() -> None:
    """Parse arguments, render SVG, and write aggregate latency statistics."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-by")
    parser.add_argument("--allow-exploratory-comparison", action="store_true")
    args = parser.parse_args()
    rows = read_metrics(args.metrics)
    plot_rows = (
        aggregate_metrics(
            rows,
            args.group_by,
            allow_exploratory_comparison=args.allow_exploratory_comparison,
        )
        if args.group_by
        else rows
    )
    render_svg(plot_rows, args.output)
    summary = {
        "request_count": len(rows),
        "latency_basis": _single_value(rows, "latency_basis"),
        "latency_scope": _single_value(rows, "latency_scope"),
        "comparison_eligible": all(
            _as_bool(row.get("comparison_eligible", False)) for row in rows
        ),
        "mean_ttft_s": statistics.fmean(row["ttft_s"] for row in rows),
        "mean_ttot_s": statistics.fmean(row["ttot_s"] for row in rows),
        "max_ttft_s": max(row["ttft_s"] for row in rows),
        "max_ttot_s": max(row["ttot_s"] for row in rows),
    }
    if args.group_by:
        summary["group_by"] = args.group_by
        summary["groups"] = [
            {
                args.group_by: row["request_id"],
                "request_count": row["request_count"],
                "mean_ttft_s": row["ttft_s"],
                "mean_ttot_s": row["ttot_s"],
            }
            for row in plot_rows
        ]
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

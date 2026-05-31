from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"


def describe(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "n": int(values.size),
    }


def welch_test(existing: np.ndarray, improved: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    existing_stats = describe(existing)
    improved_stats = describe(improved)

    mean_difference = improved_stats["mean"] - existing_stats["mean"]
    standard_error = math.sqrt(
        existing_stats["std"] ** 2 / existing_stats["n"]
        + improved_stats["std"] ** 2 / improved_stats["n"]
    )
    t_statistic = mean_difference / standard_error

    numerator = (
        existing_stats["std"] ** 2 / existing_stats["n"]
        + improved_stats["std"] ** 2 / improved_stats["n"]
    ) ** 2
    denominator = (
        (existing_stats["std"] ** 2 / existing_stats["n"]) ** 2 / (existing_stats["n"] - 1)
        + (improved_stats["std"] ** 2 / improved_stats["n"]) ** 2 / (improved_stats["n"] - 1)
    )
    degrees_of_freedom = numerator / denominator

    p_value = math.erfc(abs(t_statistic) / math.sqrt(2))
    z_critical = NormalDist().inv_cdf(1 - alpha / 2)
    margin = z_critical * standard_error
    confidence_interval = [mean_difference - margin, mean_difference + margin]

    relative_improvement = (
        (existing_stats["mean"] - improved_stats["mean"]) / existing_stats["mean"]
    )

    return {
        "alpha": alpha,
        "existing_system": existing_stats,
        "improved_system": improved_stats,
        "mean_difference_seconds": float(mean_difference),
        "relative_latency_reduction": float(relative_improvement),
        "standard_error": float(standard_error),
        "t_statistic": float(t_statistic),
        "degrees_of_freedom": float(degrees_of_freedom),
        "p_value_two_sided": float(p_value),
        "p_value_text": "< 1e-300" if p_value == 0.0 else f"{p_value:.6g}",
        "confidence_interval_95_seconds": [float(v) for v in confidence_interval],
        "reject_h0": bool(p_value < alpha and confidence_interval[1] < 0),
        "decision": (
            "Adopt the improved serving path"
            if p_value < alpha and confidence_interval[1] < 0
            else "Keep the existing serving path"
        ),
    }


def points_to_polyline(
    centers: np.ndarray,
    density: np.ndarray,
    *,
    x_min: float,
    x_max: float,
    y_max: float,
    width: int,
    height: int,
    padding: int,
) -> str:
    points = []
    for x, y in zip(centers, density, strict=True):
        svg_x = padding + (x - x_min) / (x_max - x_min) * (width - 2 * padding)
        svg_y = height - padding - (y / y_max) * (height - 2 * padding)
        points.append(f"{svg_x:.2f},{svg_y:.2f}")
    return " ".join(points)


def write_svg(existing: np.ndarray, improved: np.ndarray, path: Path) -> None:
    width = 960
    height = 540
    padding = 64
    bins = np.linspace(0.5, 5.0, 100)

    existing_density, edges = np.histogram(existing, bins=bins, density=True)
    improved_density, _ = np.histogram(improved, bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    y_max = float(max(existing_density.max(), improved_density.max()) * 1.12)

    existing_points = points_to_polyline(
        centers,
        existing_density,
        x_min=float(bins.min()),
        x_max=float(bins.max()),
        y_max=y_max,
        width=width,
        height=height,
        padding=padding,
    )
    improved_points = points_to_polyline(
        centers,
        improved_density,
        x_min=float(bins.min()),
        x_max=float(bins.max()),
        y_max=y_max,
        width=width,
        height=height,
        padding=padding,
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{padding}" y="38" font-family="Arial" font-size="24" font-weight="700">Latency distribution comparison</text>
  <line x1="{padding}" y1="{height - padding}" x2="{width - padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5"/>
  <line x1="{padding}" y1="{padding}" x2="{padding}" y2="{height - padding}" stroke="#333" stroke-width="1.5"/>
  <text x="{width / 2 - 76:.0f}" y="{height - 20}" font-family="Arial" font-size="16">Response time, seconds</text>
  <text x="18" y="{height / 2 + 64:.0f}" transform="rotate(-90 18,{height / 2 + 64:.0f})" font-family="Arial" font-size="16">Density</text>
  <polyline points="{existing_points}" fill="none" stroke="#d94841" stroke-width="3"/>
  <polyline points="{improved_points}" fill="none" stroke="#2ca25f" stroke-width="3"/>
  <rect x="{width - 290}" y="78" width="220" height="72" fill="#fff" stroke="#ddd"/>
  <line x1="{width - 270}" y1="104" x2="{width - 220}" y2="104" stroke="#d94841" stroke-width="4"/>
  <text x="{width - 208}" y="109" font-family="Arial" font-size="15">Existing system</text>
  <line x1="{width - 270}" y1="132" x2="{width - 220}" y2="132" stroke="#2ca25f" stroke-width="4"/>
  <text x="{width - 208}" y="137" font-family="Arial" font-size="15">Improved system</text>
  <text x="{padding}" y="{height - padding + 28}" font-family="Arial" font-size="13">0.5</text>
  <text x="{width - padding - 20}" y="{height - padding + 28}" font-family="Arial" font-size="13">5.0</text>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    existing = summary["existing_system"]
    improved = summary["improved_system"]
    ci_low, ci_high = summary["confidence_interval_95_seconds"]

    markdown = f"""# MDD-анализ latency

## Данные

Используются два набора из условия:

- существующая система: `N(3.5, 0.4)`, `n = {existing["n"]}`;
- улучшенная система: `N(2.0, 0.4)`, `n = {improved["n"]}`
- seed: `42`.

График: `reports/latency_distribution.svg`.

## Метрики

| Метрика | Существующая система | Улучшенная система |
| --- | ---: | ---: |
| Mean latency, sec | {existing["mean"]:.4f} | {improved["mean"]:.4f} |
| Std, sec | {existing["std"]:.4f} | {improved["std"]:.4f} |
| Median, sec | {existing["median"]:.4f} | {improved["median"]:.4f} |
| P95, sec | {existing["p95"]:.4f} | {improved["p95"]:.4f} |
| P99, sec | {existing["p99"]:.4f} | {improved["p99"]:.4f} |

## Гипотезы

`H0`: средняя latency улучшенной системы не ниже latency существующей системы.

`H1`: средняя latency улучшенной системы ниже latency существующей системы.

## Тест

Использован Welch t-test для двух независимых выборок.

- alpha: `{summary["alpha"]}`;
- mean difference `improved - existing`: `{summary["mean_difference_seconds"]:.4f}` сек.
- 95% confidence interval: `[{ci_low:.4f}, {ci_high:.4f}]` сек.;
- t-statistic: `{summary["t_statistic"]:.4f}`
- p-value: `{summary["p_value_text"]}`.

## Вывод

`H0` отклоняется. Улучшенная система снижает среднее время ответа примерно на `{summary["relative_latency_reduction"] * 100:.2f}%`.

Решение: принять improved serving path.
"""
    path.write_text(markdown, encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    existing_system_responses = np.random.normal(loc=3.5, scale=0.4, size=500_000)
    improved_system_responses = np.random.normal(loc=2.0, scale=0.4, size=500_000)

    summary = welch_test(existing_system_responses, improved_system_responses)
    summary["source"] = "Synthetic latency samples from the assignment statement"
    summary["random_seed"] = 42

    summary_path = REPORTS_DIR / "mdd_latency_summary.json"
    svg_path = REPORTS_DIR / "latency_distribution.svg"
    markdown_path = DOCS_DIR / "mdd_latency_analysis.md"

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_svg(existing_system_responses, improved_system_responses, svg_path)
    write_markdown(summary, markdown_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Summary saved to: {summary_path}")
    print(f"Visualization saved to: {svg_path}")
    print(f"Markdown saved to: {markdown_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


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


def write_latency_plot(existing: np.ndarray, improved: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0.5, 5.0, 90)

    ax.hist(
        existing,
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.35,
        color="#d94841",
        label="Существующая система",
    )
    ax.hist(
        improved,
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.35,
        color="#2ca25f",
        label="Улучшенная система",
    )

    ax.set_title("Сравнение времени отклика системы")
    ax.set_xlabel("Время отклика, секунды")
    ax.set_ylabel("Плотность")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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

График: `reports/latency_distribution.svg`, построен через matplotlib.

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
    write_latency_plot(existing_system_responses, improved_system_responses, svg_path)
    write_markdown(summary, markdown_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Summary saved to: {summary_path}")
    print(f"Visualization saved to: {svg_path}")
    print(f"Markdown saved to: {markdown_path}")


if __name__ == "__main__":
    main()

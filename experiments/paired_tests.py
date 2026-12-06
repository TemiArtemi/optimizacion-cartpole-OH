import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.stats import wilcoxon

LOG_DIRECTORY = Path(__file__).resolve().parents[1] / "results" / "logs"
LOG_PATH = LOG_DIRECTORY / "paired_tests.log"
FIELD_PATTERN = re.compile(r"([a-z_]+)=([0-9]+(?:\.[0-9]+)?)")
SEED_PATTERN = re.compile(r"(?:^|\.)seed=")


def parse_seed_lines(log_name: str, prefix: str = "") -> dict[str, list[float]]:
    """Collects every numeric field of the per-seed lines of a log, optionally filtered by prefix."""
    columns: dict[str, list[float]] = {}
    for line in (LOG_DIRECTORY / log_name).read_text().splitlines():
        if not SEED_PATTERN.search(line) or not line.startswith(prefix):
            continue
        for key, value in FIELD_PATTERN.findall(line[len(prefix):]):
            columns.setdefault(key, []).append(float(value))
    return columns


def paired_test(advantages: NDArray[np.float64]) -> tuple[int, int, float]:
    """Returns wins, ties and the one-sided Wilcoxon p-value of positive paired advantages."""
    rounded = np.round(advantages, 6)
    wins = int(np.sum(rounded > 0))
    ties = int(np.sum(rounded == 0))
    p_value = float(wilcoxon(rounded, alternative="greater", zero_method="wilcox").pvalue)
    return wins, ties, p_value


def build_comparisons() -> dict[str, NDArray[np.float64]]:
    """Builds the paired advantage of the first method over the second for every comparison."""
    phase1 = parse_seed_lines("phase1_check.log")
    tournament = parse_seed_lines("operator_comparison.log", "tournament_one_point.")
    roulette = parse_seed_lines("operator_comparison.log", "roulette_one_point.")
    letter = parse_seed_lines("phase3_check.log")
    return {
        "cartpole genetic vs random (evaluations to target)": np.array(phase1["random_target"])
        - np.array(phase1["genetic_target"]),
        "cartpole roulette vs tournament (evaluations to target)": np.array(tournament["target"])
        - np.array(roulette["target"]),
        "letter genetic vs random (validation)": np.array(letter["genetic_val"]) - np.array(letter["random_val"]),
        "letter genetic vs random (test)": np.array(letter["genetic_test"]) - np.array(letter["random_test"]),
        "letter random vs default (test)": np.array(letter["random_test"]) - np.array(letter["default_test"]),
    }


def main() -> None:
    """Runs the paired one-sided Wilcoxon tests over the logged seeds and saves the summary."""
    log_lines: list[str] = []
    for name, advantages in build_comparisons().items():
        wins, ties, p_value = paired_test(advantages)
        log_lines.append(f"{name}: wins={wins} ties={ties} seeds={advantages.size} p={p_value:.4f}")
    print("\n".join(log_lines))
    LOG_PATH.write_text("\n".join(log_lines) + "\n")
    print(f"log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()

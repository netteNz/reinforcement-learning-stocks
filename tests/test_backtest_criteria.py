"""_check_criteria judges against the buy-and-hold baseline it is given, not a hardcoded table."""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import backtest_exit_rules as ber  # noqa: E402

MODEL = {"sharpe": 1.20, "max_drawdown": -0.30, "exit_rate": 0.05, "win_rate": 0.10}


def test_module_has_no_hardcoded_baselines():
    assert not hasattr(ber, "BASELINES")


def test_criteria_follow_the_baseline_passed_in():
    weak = {"sharpe": 1.00, "max_drawdown": -0.29}
    strong = {"sharpe": 1.50, "max_drawdown": -0.20}

    lines_weak = ber._check_criteria("amd", MODEL, "trailing_8pct", weak)
    lines_strong = ber._check_criteria("amd", MODEL, "trailing_8pct", strong)

    assert len(lines_weak) == 3  # Sharpe, drawdown, exit rate; no win-rate gate
    assert not any("win_rate" in line for line in lines_weak)
    assert "Sharpe > buy-and-hold (1.000): PASS" in lines_weak[0]
    assert "PASS" in lines_weak[1]  # -0.30 >= -0.29 - 0.02
    assert "Sharpe > buy-and-hold (1.500): FAIL" in lines_strong[0]
    assert "FAIL" in lines_strong[1]  # -0.30 < -0.20 - 0.02
    assert "PASS" in lines_weak[2] and "PASS" in lines_strong[2]


def test_equal_sharpe_does_not_pass():
    lines = ber._check_criteria("amd", MODEL, "no_exit", {"sharpe": 1.20, "max_drawdown": -0.30})
    assert "FAIL" in lines[0]

"""After-the-fact check: rescore the recent US period on fund prices (VTSMX, then VTI) instead of the French market.

Not part of the pass rules. Usage: python -m experiments.trend_401k_v1.source_check
"""

from __future__ import annotations

import pandas as pd

from experiments.trend_401k_v1 import strategy as st
from experiments.trend_401k_v1.data import load_us
from experiments.trend_401k_v1.run import OUT, SPLIT
from src.fund_backtest import load_fund, splice
from src.portfolio_policy import load_cpi


def main() -> None:
    us, cpi = load_us(), load_cpi()
    choices = pd.read_csv(OUT / "choices.csv").set_index("year")["pair"]
    if choices.nunique() != 1:
        raise RuntimeError("the learner changed pairs; stitch them instead")
    fund = splice(load_fund("VTI"), load_fund("VTSMX"))["total"].reindex(us.index)
    # The French market fills the days before the fund existed (1992), for signal warm-up only.
    fund = fund.fillna(us["stock"])
    end, rows = us.index[-1], []
    for source, stock in (("French market", us["stock"]), ("VTSMX/VTI fund", fund)):
        frame = us.loc[stock.index]
        level = (1.0 + stock).cumprod()
        for rule, pair in (("fixed", st.FIXED_PAIR), ("learned", choices.iloc[0])):
            sleeve = st.sleeve_returns(stock, frame["cash"], st.pair_position(level, pair))
            # k needs 10 years of history, so both sources use the French one.
            french = st.sleeve_returns(us["stock"], us["cash"], st.pair_position((1.0 + us["stock"]).cumprod(), pair))
            k = {y: 0.7 * st.risk_ratio(french, us["stock"], y) for y in range(1993, end.year + 1)}
            acct = st.run_account(sleeve, frame["bonds"], 0.7, cpi, SPLIT, end)
            plain = st.run_account(stock, frame["bonds"], k, cpi, SPLIT, end)
            held = st.run_account(stock, frame["bonds"], 0.7, cpi, SPLIT, end)
            rows.append({
                "source": source, "rule": rule, "rule_irr": acct.irr, "plain_irr": plain.irr, "held_irr": held.irr,
                "rule_drop": acct.max_drawdown, "plain_drop": plain.max_drawdown, "held_drop": held.max_drawdown,
                "beats_plain": all(st.beats_plain(acct, plain).values()),
                "beats_holding": all(st.beats_holding(acct, held, 0.7).values()),
            })
    out = pd.DataFrame(rows).round(6)
    out.to_csv(OUT / "source_check.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

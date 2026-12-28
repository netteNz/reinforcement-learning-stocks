"""Unit tests for Track 2 edgar_diff_v1 (offline, zero network / zero GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from experiments.edgar_diff_v1.fetch_data import (
    RateLimiter,
    build_same_form_pairs,
    clean_filing_html,
    extract_same_form_diff,
    load_sec_user_agent,
    map_acceptance_to_effective_date,
    select_recent_filings,
)
from experiments.edgar_diff_v1.scorers import (
    LLM_RESPONSE_FORMAT,
    EdgarDiffScore,
    load_llm_scores_jsonl,
    score_lexical,
    score_llm,
)
from experiments.edgar_diff_v1.spec import (
    assemble_daily_panel,
    estimate_capacity_impact,
    get_spec,
)
from experiments.edgar_diff_v1.universe import (
    SECTOR_MAP,
    UNIVERSE_25,
    UNIVERSE_50,
    get_universe,
)
from src.research.runner import evaluate_config


def test_universe_prefix_uniqueness_and_sector_coverage() -> None:
    assert len(UNIVERSE_50) == 50
    assert len(set(UNIVERSE_50)) == 50
    assert UNIVERSE_25 == UNIVERSE_50[:25]
    assert get_universe(25) == UNIVERSE_25
    assert get_universe(50) == UNIVERSE_50
    assert set(UNIVERSE_50) == set(SECTOR_MAP.keys())

    all_sectors = set(SECTOR_MAP.values())
    assert len(all_sectors) == 11

    counts_25 = pd.Series([SECTOR_MAP[t] for t in UNIVERSE_25]).value_counts()
    assert set(counts_25.index) == all_sectors
    assert (counts_25 >= 2).all() and (counts_25 <= 3).all()

    with pytest.raises(ValueError):
        get_universe(0)
    with pytest.raises(ValueError):
        get_universe(51)


def test_load_sec_user_agent_validation_and_redaction(tmp_path: Path) -> None:
    missing = tmp_path / "missing.env"
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        load_sec_user_agent(missing)

    bad_env = tmp_path / "bad.env"
    secret_bad = "MyApp/1.0 (dev@localhost)"
    bad_env.write_text(f'SEC_USER_AGENT="{secret_bad}"\n', encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        load_sec_user_agent(bad_env)
    assert secret_bad not in str(exc_info.value)
    assert "dev@" not in str(exc_info.value)

    good_env = tmp_path / "good.env"
    good_env.write_text('SEC_USER_AGENT="ResearchBot/1.0 (ops@example.com)"\n', encoding="utf-8")
    assert load_sec_user_agent(good_env) == "ResearchBot/1.0 (ops@example.com)"


def test_rate_limiter_enforces_sec_cap() -> None:
    limiter = RateLimiter(min_interval=0.01)
    assert limiter.min_interval >= 1.0 / 8.0


def test_map_acceptance_to_effective_date_zero_lookahead() -> None:
    # Summer EDT (UTC-4): 15:59 ET = 19:59 UTC, 16:00 ET = 20:00 UTC.
    # Omit 2025-07-04 (Independence Day) to verify holiday skip.
    dates = pd.DatetimeIndex(
        [
            "2025-07-02",
            "2025-07-03",
            "2025-07-07",
            "2025-07-08",
        ],
        tz="UTC",
    )

    # Strictly before 16:00 ET on trading day -> same session close.
    t_before = map_acceptance_to_effective_date("2025-07-02T19:59:59Z", "2025-07-02", dates)
    assert t_before == pd.Timestamp("2025-07-02", tz="UTC")

    # Exact 16:00:00 ET -> strictly next session.
    t_exact = map_acceptance_to_effective_date("2025-07-02T20:00:00Z", "2025-07-02", dates)
    assert t_exact == pd.Timestamp("2025-07-03", tz="UTC")

    # After close on Thursday before July 4th holiday + weekend -> Monday 2025-07-07.
    t_holiday = map_acceptance_to_effective_date("2025-07-03T21:15:00Z", "2025-07-03", dates)
    assert t_holiday == pd.Timestamp("2025-07-07", tz="UTC")

    # Weekend acceptance -> Monday 2025-07-07.
    t_weekend = map_acceptance_to_effective_date("2025-07-05T14:00:00Z", "2025-07-05", dates)
    assert t_weekend == pd.Timestamp("2025-07-07", tz="UTC")

    # Missing acceptance timestamp falls back to 16:01 ET -> next trading session.
    t_missing = map_acceptance_to_effective_date(None, "2025-07-02", dates)
    assert t_missing == pd.Timestamp("2025-07-03", tz="UTC")

    # Past final trading date -> None.
    t_past = map_acceptance_to_effective_date("2025-07-08T22:00:00Z", "2025-07-08", dates)
    assert t_past is None


def test_build_same_form_pairs_and_select_recent_filings() -> None:
    filings = [
        {"accession": "a1", "form": "10-K", "filing_date": "2023-02-01", "acceptance_dt": "2023-02-01T21:00:00Z"},
        {"accession": "a2", "form": "10-K/A", "filing_date": "2023-03-01", "acceptance_dt": "2023-03-01T21:00:00Z"},
        {"accession": "a3", "form": "10-Q", "filing_date": "2023-05-01", "acceptance_dt": "2023-05-01T21:00:00Z"},
        {"accession": "a4", "form": "10-Q/A", "filing_date": "2023-05-15", "acceptance_dt": "2023-05-15T21:00:00Z"},
        {"accession": "a5", "form": "10-Q", "filing_date": "2023-08-01", "acceptance_dt": "2023-08-01T21:00:00Z"},
        {"accession": "a6", "form": "10-Q", "filing_date": "2023-11-01", "acceptance_dt": "2023-11-01T21:00:00Z"},
        {"accession": "a7", "form": "10-K", "filing_date": "2024-02-01", "acceptance_dt": "2024-02-01T21:00:00Z"},
        {"accession": "a8", "form": "10-Q", "filing_date": "2024-05-01", "acceptance_dt": "2024-05-01T21:00:00Z"},
    ]
    pairs = build_same_form_pairs(filings)
    acc_pairs = [(p["accession"], c["accession"], c["form"]) for p, c in pairs]
    assert acc_pairs == [
        ("a3", "a5", "10-Q"),
        ("a5", "a6", "10-Q"),
        ("a1", "a7", "10-K"),
        ("a6", "a8", "10-Q"),
    ]
    # Ensure amendments never leak into pairs.
    flat = {acc for p, c in pairs for acc in (p["accession"], c["accession"])}
    assert "a2" not in flat and "a4" not in flat

    selected = select_recent_filings(filings, max_filings=4)
    assert len(selected) == 4
    assert len(build_same_form_pairs(selected)) >= 2


def test_clean_filing_html_strips_scripts_ixbrl_and_numeric_tables() -> None:
    html = """
    <html>
      <head>
        <style>.x { color: red; }</style>
        <script>console.log("ignore this secret script text that is long enough");</script>
      </head>
      <body>
        <ix:header><ix:hidden>Hidden inline XBRL metadata tag content that is very long.</ix:hidden></ix:header>
        <p>Table of Contents</p>
        <p>Short note.</p>
        <table>
          <tr><td>Revenue</td><td>$12,345</td><td>$11,234</td><td>9.9%</td></tr>
          <tr><td>Operating Income</td><td>$4,567</td><td>$3,987</td><td>14.5%</td></tr>
        </table>
        <table>
          <tr><td>Our supply chain experienced modest component delays across two Asian facilities during the quarter.</td></tr>
        </table>
        <div>
          <p>Management identified a material weakness in internal control over financial reporting related to inventory.</p>
        </div>
      </body>
    </html>
    """
    paras = clean_filing_html(html)
    joined = " ".join(paras)
    assert "secret script" not in joined
    assert "Hidden inline XBRL" not in joined
    assert "color: red" not in joined
    assert "$12,345" not in joined
    assert "Table of Contents" not in joined
    assert len(paras) == 2
    assert any("supply chain" in p for p in paras)
    assert any("material weakness" in p for p in paras)


def test_extract_same_form_diff_prioritizes_keywords_and_caps_chars() -> None:
    unchanged = "Revenue grew steadily across our core North American retail footprint during the reporting period."
    boring = "We continue to evaluate office lease renewals across regional corporate hubs to optimize floor space utilization."
    risk_para = (
        "During the quarter we received a regulatory subpoena related to antitrust scrutiny "
        "and disclosed a potential impairment alongside rising DSO levels."
    )
    handsome_para = "Our handsome flagship showroom design won several regional architectural awards during the third quarter."

    diff = extract_same_form_diff(
        prev_paras=[unchanged],
        curr_paras=[unchanged, boring, handsome_para, risk_para],
        max_chars=len(risk_para) + 20,
    )
    assert diff["n_added_paras"] == 3
    assert diff["diff_text"] == risk_para
    assert len(diff["diff_text"]) <= len(risk_para) + 20
    assert unchanged not in diff["diff_text"]

    # Word-boundary check: "handsome" must not outrank genuine text via "dso" substring.
    full = extract_same_form_diff(
        prev_paras=[],
        curr_paras=[boring, handsome_para, risk_para],
        max_chars=2000,
    )
    assert full["diff_text"].startswith(risk_para)
    assert full["diff_text"].index(boring) < full["diff_text"].index(handsome_para)


def test_edgar_diff_score_pydantic_bounds() -> None:
    ok = EdgarDiffScore(
        risk_delta=-0.25,
        guidance_tone=0.6,
        novelty=0.8,
        confidence=0.9,
        rationale="Moderate margin headwind offset by raised outlook.",
    )
    assert ok.risk_delta == -0.25

    with pytest.raises(ValidationError):
        EdgarDiffScore(risk_delta=1.5, guidance_tone=0.0, novelty=0.5, confidence=0.5)
    with pytest.raises(ValidationError):
        EdgarDiffScore(risk_delta=0.0, guidance_tone=-1.1, novelty=0.5, confidence=0.5)
    with pytest.raises(ValidationError):
        EdgarDiffScore(risk_delta=0.0, guidance_tone=0.0, novelty=-0.1, confidence=0.5)
    with pytest.raises(ValidationError):
        EdgarDiffScore(risk_delta=0.0, guidance_tone=0.0, novelty=0.5, confidence=1.2)


def test_score_llm_payload_resume_and_error_resilience(tmp_path: Path) -> None:
    # Ensure no maxLength clip exists anywhere in the JSON schema response_format.
    props = LLM_RESPONSE_FORMAT["json_schema"]["schema"]["properties"]
    assert "maxLength" not in props["rationale"]

    diffs_df = pd.DataFrame(
        [
            {
                "accession": "acc-1",
                "symbol": "AAPL",
                "form": "10-Q",
                "filing_date": "2025-05-01",
                "diff_text": "New subpoena disclosed regarding app store billing.",
            },
            {
                "accession": "acc-2",
                "symbol": "JNJ",
                "form": "10-Q",
                "filing_date": "2025-05-02",
                "diff_text": "Litigation reserve increased moderately.",
            },
        ]
    )

    seen_payloads: list[dict] = []
    call_count = {"acc-2": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        user_msg = body["messages"][1]["content"]
        if "AAPL" in user_msg:
            content = json.dumps(
                {
                    "risk_delta": 0.7,
                    "guidance_tone": -0.2,
                    "novelty": 0.9,
                    "confidence": 0.88,
                    "rationale": "New regulatory subpoena increases legal exposure.",
                }
            )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 42}},
            )
        call_count["acc-2"] += 1
        if call_count["acc-2"] == 1:
            return httpx.Response(500, text="transient failure")
        content = json.dumps(
            {
                "risk_delta": 0.3,
                "guidance_tone": 0.1,
                "novelty": 0.4,
                "confidence": 0.85,
                "rationale": "Modest increase in litigation reserve.",
            }
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}], "usage": {"completion_tokens": 35}},
        )

    out_jsonl = tmp_path / "llm_scores.jsonl"
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport, base_url="http://127.0.0.1:8080") as client:
        first = score_llm(diffs_df, out_jsonl=out_jsonl, client=client)
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert seen_payloads[0]["temperature"] == 0.0
        assert seen_payloads[0]["max_tokens"] == 384
        assert seen_payloads[0]["response_format"] == LLM_RESPONSE_FORMAT
        # acc-1 succeeded while acc-2 errored cleanly without aborting the batch.
        assert list(first["accession"]) == ["acc-1"]
        all_after_first = load_llm_scores_jsonl(out_jsonl)
        assert set(all_after_first["accession"]) == {"acc-1", "acc-2"}
        assert all_after_first.loc[all_after_first["accession"] == "acc-2", "llm_status"].iloc[0] == "error"

        # Second run must skip acc-1 and retry only acc-2.
        second = score_llm(diffs_df, out_jsonl=out_jsonl, client=client)
        assert len(seen_payloads) == 3
        assert "JNJ" in seen_payloads[2]["messages"][1]["content"]
        assert set(second["accession"]) == {"acc-1", "acc-2"}


def test_score_lexical_identical_vs_changed() -> None:
    base = (
        "Our semiconductor supply chain operated smoothly with stable gross margin "
        "and strong liquidity across all operating segments during the period."
    )
    changed = (
        "We received a regulatory subpoena amid severe tariff disruption, "
        "impairment charges, litigation claims, and declining gross margin."
    )
    df = pd.DataFrame(
        [
            {"accession": "same", "prev_text": base, "curr_text": base, "prev_char_len": len(base), "curr_char_len": len(base)},
            {"accession": "diff", "prev_text": base, "curr_text": changed, "prev_char_len": len(base), "curr_char_len": len(changed)},
        ]
    )
    res = score_lexical(df)
    assert res.loc[0, "lex_tfidf_dist"] == pytest.approx(0.0, abs=1e-9)
    assert res.loc[0, "lex_jaccard_diff"] == pytest.approx(0.0, abs=1e-9)
    assert res.loc[0, "lex_risk_word_delta"] == pytest.approx(0.0, abs=1e-9)
    assert res.loc[1, "lex_tfidf_dist"] > 0.5
    assert res.loc[1, "lex_jaccard_diff"] > 0.5
    assert res.loc[1, "lex_risk_word_delta"] > 0.0


def test_assemble_daily_panel_causality_and_staleness_cutoff() -> None:
    dates = pd.date_range("2025-01-01", periods=120, freq="D", tz="UTC")
    prices_df = pd.DataFrame(
        {
            "timestamp": dates,
            "symbol": "AAPL",
            "close": np.linspace(100.0, 120.0, len(dates)),
            "quote_volume": 1e9,
            "fwd_return": 0.01,
        }
    )
    # Two same-day filings on day 10 -> deterministic mean (0.2 + 0.6) / 2 = 0.4.
    diffs_df = pd.DataFrame(
        [
            {"symbol": "AAPL", "t_eff": dates[10], "llm_risk_delta": 0.2, "lex_tfidf_dist": 0.1},
            {"symbol": "AAPL", "t_eff": dates[10], "llm_risk_delta": 0.6, "lex_tfidf_dist": 0.3},
        ]
    )
    panel = assemble_daily_panel(prices_df, diffs_df, max_stale_days=95)
    # Strictly before t_eff -> NaN (zero look-ahead).
    assert panel.loc[panel["timestamp"] < dates[10], "llm_risk_delta"].isna().all()
    # Exact t_eff -> averaged score.
    assert panel.loc[panel["timestamp"] == dates[10], "llm_risk_delta"].iloc[0] == pytest.approx(0.4)
    # Exactly 95 calendar days after t_eff -> still active.
    assert panel.loc[panel["timestamp"] == dates[105], "llm_risk_delta"].iloc[0] == pytest.approx(0.4)
    # 96 calendar days after t_eff -> expired to NaN.
    assert panel.loc[panel["timestamp"] == dates[106], "llm_risk_delta"].isna().all()
    # Causal 20d volatility warmed up by day 10 (min_periods=10 on pct_change starting day 1).
    assert panel.loc[panel["timestamp"] < dates[10], "raw_vol_20d"].isna().all()
    assert panel.loc[panel["timestamp"] == dates[10], "raw_vol_20d"].notna().all()


def test_spec_contract_smoke_and_capacity_impact() -> None:
    spec = get_spec()
    full_cfgs = spec.default_configs(smoke=False)
    assert len(full_cfgs) == 6
    assert {c.params["variant"] for c in full_cfgs} == {
        "lexical_only",
        "finbert_only",
        "llm_risk_only",
        "llm_composite",
        "lexical_finbert",
        "all_3_layers",
    }
    smoke_cfgs = spec.default_configs(smoke=True)
    assert len(smoke_cfgs) == 1

    row, scored = evaluate_config(spec, smoke_cfgs[0], smoke=True, unlock_holdout=False)
    assert row["exp_id"] == "edgar_diff_v1"
    assert row["market"] == "stocks"
    assert row["holdout_unlocked"] is False
    assert not scored.empty
    assert scored["score"].notna().any()

    # Verify graceful degradation when FinBERT columns are absent.
    panel = spec.load_panel(smoke_cfgs[0], smoke=True).drop(
        columns=["finbert_pos_prob", "finbert_neg_prob", "finbert_net_sent"]
    )
    X = spec.compute_features(panel, full_cfgs[-1])
    preds = spec.fit_predict(X.iloc[:50], panel["fwd_return"].iloc[:50], X.iloc[50:100], full_cfgs[-1])
    assert preds.notna().any()

    cap = estimate_capacity_impact(panel, portfolio_notional=100_000.0, top_frac=0.2)
    assert cap["mean_cost_bps"] > 0.0
    assert cap["p95_cost_bps"] >= cap["mean_cost_bps"]
    assert 0.0 < cap["avg_participation_rate"] < 1.0

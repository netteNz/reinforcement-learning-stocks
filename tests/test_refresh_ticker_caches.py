import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import refresh_ticker_caches  # noqa: E402


def test_refresh_ticker_only_refreshes_existing_variant(tmp_path, monkeypatch) -> None:
    raw_path = tmp_path / "tech_training_data_zzz.parquet"
    raw_path.touch()
    stationary_path = tmp_path / "tech_training_data_zzz_stationary.parquet"

    def fake_cache_path(ticker, stationary=False, interval="1d"):
        return stationary_path if stationary else raw_path

    calls = []
    monkeypatch.setattr(refresh_ticker_caches, "get_cache_path_for_ticker", fake_cache_path)
    monkeypatch.setattr(refresh_ticker_caches, "get_tech_training_data", lambda **kw: calls.append(kw))

    refreshed = refresh_ticker_caches.refresh_ticker("zzz")

    assert refreshed == ["tech_training_data_zzz.parquet"]
    assert len(calls) == 1
    assert calls[0]["use_stationary_features"] is False
    assert calls[0]["refresh"] is True
    assert calls[0]["news_refresh"] is False


def test_refresh_ticker_refreshes_both_variants_when_both_exist(tmp_path, monkeypatch) -> None:
    raw_path = tmp_path / "tech_training_data_yyy.parquet"
    stationary_path = tmp_path / "tech_training_data_yyy_stationary.parquet"
    raw_path.touch()
    stationary_path.touch()

    def fake_cache_path(ticker, stationary=False, interval="1d"):
        return stationary_path if stationary else raw_path

    calls = []
    monkeypatch.setattr(refresh_ticker_caches, "get_cache_path_for_ticker", fake_cache_path)
    monkeypatch.setattr(refresh_ticker_caches, "get_tech_training_data", lambda **kw: calls.append(kw))

    refreshed = refresh_ticker_caches.refresh_ticker("yyy")

    assert refreshed == ["tech_training_data_yyy.parquet", "tech_training_data_yyy_stationary.parquet"]
    assert len(calls) == 2
    assert calls[1]["use_stationary_features"] is True


def test_refresh_ticker_no_existing_cache_refreshes_nothing(tmp_path, monkeypatch) -> None:
    raw_path = tmp_path / "tech_training_data_xxx.parquet"
    stationary_path = tmp_path / "tech_training_data_xxx_stationary.parquet"

    def fake_cache_path(ticker, stationary=False, interval="1d"):
        return stationary_path if stationary else raw_path

    calls = []
    monkeypatch.setattr(refresh_ticker_caches, "get_cache_path_for_ticker", fake_cache_path)
    monkeypatch.setattr(refresh_ticker_caches, "get_tech_training_data", lambda **kw: calls.append(kw))

    refreshed = refresh_ticker_caches.refresh_ticker("xxx")

    assert refreshed == []
    assert calls == []

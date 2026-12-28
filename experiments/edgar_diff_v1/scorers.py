"""Three-layer scoring pipeline for edgar_diff_v1: Lexical, FinBERT, and local LLM."""

from __future__ import annotations

import collections
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from rich.console import Console, Group
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_ALPHA_TOKEN_RE = re.compile(r"[a-z]{3,}")
_GOING_CONCERN_RE = re.compile(r"\bgoing\s+concern\b", re.IGNORECASE)

# Curated Loughran-McDonald negative / uncertainty / litigation lexicon.
RISK_WORDS: frozenset[str] = frozenset(
    {
        "adverse", "adversely", "allegation", "allegations", "alleged", "antitrust",
        "approximately", "assume", "assuming", "bankruptcy", "breach", "claim",
        "claims", "concern", "contingencies", "contingency", "could", "covenant",
        "cybersecurity", "damages", "decline", "declined", "default", "defaulted",
        "defendant", "deficiencies", "deficiency", "deficit", "delay", "delayed",
        "delays", "deteriorated", "deterioration", "disruption", "disruptions",
        "doubt", "downgrade", "downgraded", "enforcement", "fine", "fines",
        "fluctuate", "fluctuations", "fraud", "impaired", "impairment", "indictment",
        "insolvency", "investigation", "lawsuit", "layoff", "layoffs", "liabilities",
        "liability", "litigation", "loss", "losses", "may", "might", "misconduct",
        "noncompliance", "outage", "penalties", "penalty", "plaintiff", "ransomware",
        "recall", "recalled", "regulatory", "resign", "resignation", "resigned",
        "restatement", "restructuring", "risk", "risks", "risky", "sanction",
        "sanctions", "settlement", "shortage", "shortages", "shortfall", "subpoena",
        "suspended", "suspension", "tariff", "tariffs", "termination", "uncertain",
        "uncertainties", "uncertainty", "unpredictable", "violation", "violations",
        "volatile", "volatility", "weakness", "writedown", "writeoff",
    }
)

LLM_SYSTEM_PROMPT = (
    "You score quarter-over-quarter / year-over-year SEC filing prose diffs. "
    "Return strictly JSON matching the schema with these exact numeric ranges:\n"
    "- `risk_delta`: float from -1.0 (much lower risk) to 0.0 (unchanged) to +1.0 (much higher risk). "
    "Score strictly on new or worsened risks (legal, regulatory, internal controls, executive exits, "
    "liquidity/DSO, supply chain, customer concentration). Never offset `risk_delta` with positive "
    "revenue growth, guidance raises, or buybacks.\n"
    "- `guidance_tone`: float from -1.0 (sharp bearish cut) to 0.0 (neutral/reaffirmed) to +1.0 (sharp bullish raise), "
    "strictly on explicit forward outlook and commentary.\n"
    "- `novelty`: float from 0.0 (boilerplate/wording tweaks) to 1.0 (major new material disclosure).\n"
    "- `confidence`: float from 0.0 (low) to 1.0 (high).\n"
    "- `rationale`: one concise sentence."
)

# No maxLength clip on `rationale` — live smoke testing proved maxLength truncates mid-word.
LLM_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "edgar_diff_score",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["risk_delta", "guidance_tone", "novelty", "confidence", "rationale"],
            "properties": {
                "risk_delta": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                "guidance_tone": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                "novelty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "rationale": {"type": "string"},
            },
        },
    },
}


class EdgarDiffScore(BaseModel):
    """Strict boundary schema for Layer 3 LLM filing-diff scores."""

    risk_delta: float = Field(ge=-1.0, le=1.0)
    guidance_tone: float = Field(ge=-1.0, le=1.0)
    novelty: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(default="")


def _risk_rate_per_1k(text: str) -> float:
    tokens = _ALPHA_TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in RISK_WORDS)
    hits += len(_GOING_CONCERN_RE.findall(text))
    return (hits / len(tokens)) * 1000.0


def score_lexical(diffs_df: pd.DataFrame) -> pd.DataFrame:
    """Layer 1 zero-GPU baseline (Lazy Prices): TF-IDF, Jaccard, length, and risk-word deltas."""
    rows: list[dict[str, Any]] = []
    for rec in diffs_df.itertuples(index=False):
        prev_text = str(getattr(rec, "prev_text", "") or "")
        curr_text = str(getattr(rec, "curr_text", "") or "")
        prev_len = float(getattr(rec, "prev_char_len", len(prev_text)) or len(prev_text))
        curr_len = float(getattr(rec, "curr_char_len", len(curr_text)) or len(curr_text))

        if not prev_text.strip() and not curr_text.strip():
            tfidf_dist = 0.0
        elif not prev_text.strip() or not curr_text.strip():
            tfidf_dist = 1.0
        else:
            try:
                vec = TfidfVectorizer(stop_words="english", max_features=20_000, sublinear_tf=True)
                mat = vec.fit_transform([prev_text, curr_text])
                sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
                tfidf_dist = float(np.clip(1.0 - sim, 0.0, 1.0))
            except ValueError:
                tfidf_dist = 0.0

        prev_toks = set(_ALPHA_TOKEN_RE.findall(prev_text.lower()))
        curr_toks = set(_ALPHA_TOKEN_RE.findall(curr_text.lower()))
        union = prev_toks | curr_toks
        jaccard_diff = 0.0 if not union else float(1.0 - len(prev_toks & curr_toks) / len(union))

        len_delta = (curr_len - prev_len) / max(prev_len, 1.0)
        risk_word_delta = _risk_rate_per_1k(curr_text) - _risk_rate_per_1k(prev_text)

        row: dict[str, Any] = {
            "lex_tfidf_dist": tfidf_dist,
            "lex_jaccard_diff": jaccard_diff,
            "lex_len_delta": float(len_delta),
            "lex_risk_word_delta": float(risk_word_delta),
        }
        if hasattr(rec, "accession"):
            row["accession"] = str(rec.accession)
        rows.append(row)

    return pd.DataFrame(rows, index=diffs_df.index)


def _chunk_text(text: str, words_per_chunk: int = 450, max_chunks: int = 6) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), words_per_chunk)
    ]
    return chunks[:max_chunks]


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def score_finbert(
    diffs_df: pd.DataFrame,
    out_path: Path,
    device: str | None = None,
    batch_size: int = 16,
    model_name: str = "ProsusAI/finbert",
) -> pd.DataFrame:
    """Layer 2: ProsusAI/finbert bf16 chunked sentiment scorer with resumable parquet cache."""
    out_path = Path(out_path)
    cols = ["accession", "finbert_pos_prob", "finbert_neg_prob", "finbert_net_sent"]
    existing = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=cols)
    done_acc = set(existing["accession"].astype(str)) if not existing.empty else set()

    pending = diffs_df.loc[~diffs_df["accession"].astype(str).isin(done_acc)].reset_index(drop=True)
    if pending.empty:
        return existing.loc[existing["accession"].astype(str).isin(set(diffs_df["accession"].astype(str)))].reset_index(drop=True)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # transformers 5.x expects dtype= (torch_dtype= is deprecated).
    dtype = torch.bfloat16 if target_device.startswith("cuda") else torch.float32

    console = Console()
    tokenizer = None
    model = None
    new_rows: list[dict[str, Any]] = []
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        model.to(target_device)
        model.eval()

        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        pos_idx = next((i for i, lbl in id2label.items() if "pos" in lbl), 0)
        neg_idx = next((i for i, lbl in id2label.items() if "neg" in lbl), 1)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            disable=not console.is_terminal,
        ) as progress:
            task = progress.add_task("Scoring FinBERT", total=len(pending))
            for rec in pending.itertuples(index=False):
                chunks = _chunk_text(str(getattr(rec, "diff_text", "") or ""))
                if not chunks:
                    pos_p, neg_p = 0.0, 0.0
                else:
                    pos_vals: list[float] = []
                    neg_vals: list[float] = []
                    with torch.inference_mode():
                        for start in range(0, len(chunks), batch_size):
                            batch = chunks[start : start + batch_size]
                            enc = tokenizer(
                                batch,
                                padding=True,
                                truncation=True,
                                max_length=512,
                                return_tensors="pt",
                            ).to(target_device)
                            probs = torch.softmax(model(**enc).logits.float(), dim=-1)
                            pos_vals.extend(probs[:, pos_idx].cpu().tolist())
                            neg_vals.extend(probs[:, neg_idx].cpu().tolist())
                    pos_p = float(np.mean(pos_vals))
                    neg_p = float(np.mean(neg_vals))

                new_rows.append(
                    {
                        "accession": str(rec.accession),
                        "finbert_pos_prob": pos_p,
                        "finbert_neg_prob": neg_p,
                        "finbert_net_sent": pos_p - neg_p,
                    }
                )
                if not console.is_terminal and len(new_rows) % 25 == 0:
                    print(f"[finbert] {len(new_rows)}/{len(pending)}")
                progress.advance(task)
    finally:
        # Release GPU VRAM explicitly before Layer 3 launches llama-server on the same RTX 5070 Ti.
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    new_df = pd.DataFrame(new_rows, columns=cols)
    frames = [df for df in (existing, new_df) if not df.empty]
    combined = pd.concat(frames, axis=0, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    combined = combined.drop_duplicates(subset=["accession"], keep="last").reset_index(drop=True)
    _atomic_write_parquet(combined, out_path)
    return combined.loc[combined["accession"].astype(str).isin(set(diffs_df["accession"].astype(str)))].reset_index(drop=True)


def load_llm_scores_jsonl(path: Path) -> pd.DataFrame:
    """Load resumable append-only LLM JSONL log, preferring latest `status == 'ok'` per accession."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(
            columns=[
                "accession",
                "llm_risk_delta",
                "llm_guidance_tone",
                "llm_novelty",
                "llm_confidence",
                "llm_rationale",
                "llm_status",
                "llm_latency_s",
                "llm_tok_s",
                "llm_error",
            ]
        )

    best: dict[str, dict[str, Any]] = {}
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            acc = str(rec.get("accession", "")).strip()
            if not acc:
                continue
            prev = best.get(acc)
            if prev is None or rec.get("status") == "ok" or prev.get("status") != "ok":
                best[acc] = rec

    rows = [
        {
            "accession": acc,
            "llm_risk_delta": rec.get("risk_delta", np.nan),
            "llm_guidance_tone": rec.get("guidance_tone", np.nan),
            "llm_novelty": rec.get("novelty", np.nan),
            "llm_confidence": rec.get("confidence", np.nan),
            "llm_rationale": str(rec.get("rationale", "")),
            "llm_status": str(rec.get("status", "error")),
            "llm_latency_s": float(rec.get("latency_s", np.nan)),
            "llm_tok_s": float(rec.get("tok_s", np.nan)),
            "llm_error": str(rec.get("error", "")),
        }
        for acc, rec in best.items()
    ]
    return pd.DataFrame(rows)


def _build_llm_table(recent_rows: collections.deque[dict[str, str]]) -> Table:
    table = Table(title="Recent LLM Scores (last 12)", expand=True)
    for col in ("Symbol", "Form", "Date", "Risk Δ", "Guide", "Nov", "tok/s", "Latency", "Status"):
        table.add_column(col, no_wrap=True)
    for row in recent_rows:
        table.add_row(
            row["symbol"],
            row["form"],
            row["date"],
            row["risk"],
            row["guide"],
            row["nov"],
            row["tok_s"],
            row["latency"],
            row["status"],
        )
    return table


def _score_one_llm(
    client: httpx.Client,
    endpoint: str,
    model: str,
    rec: Any,
) -> dict[str, Any]:
    diff_text = str(getattr(rec, "diff_text", "") or "").strip()
    symbol = str(getattr(rec, "symbol", ""))
    form = str(getattr(rec, "form", ""))
    filing_date = str(getattr(rec, "filing_date", ""))
    accession = str(getattr(rec, "accession", ""))

    user_prompt = (
        f"Issuer: {symbol} | Form: {form} | Filing Date: {filing_date}\n\n"
        f"Added/changed prose vs prior same-form filing:\n{diff_text}"
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 384,
        # Disabling Gemma 4 thinking avoids ~8x latency blowup on structured classification.
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": LLM_RESPONSE_FORMAT,
    }

    t0 = time.perf_counter()
    try:
        resp = client.post(endpoint, json=payload)
        resp.raise_for_status()
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        parsed = EdgarDiffScore.model_validate_json(content)
        latency = max(time.perf_counter() - t0, 1e-6)
        comp_tokens = float(body.get("usage", {}).get("completion_tokens", 0) or 0)
        tok_s = comp_tokens / latency if comp_tokens > 0 else 0.0
        return {
            "accession": accession,
            "symbol": symbol,
            "form": form,
            "filing_date": filing_date,
            "status": "ok",
            "risk_delta": parsed.risk_delta,
            "guidance_tone": parsed.guidance_tone,
            "novelty": parsed.novelty,
            "confidence": parsed.confidence,
            "rationale": parsed.rationale,
            "latency_s": round(latency, 3),
            "tok_s": round(tok_s, 1),
            "error": "",
        }
    except Exception as exc:
        latency = max(time.perf_counter() - t0, 1e-6)
        return {
            "accession": accession,
            "symbol": symbol,
            "form": form,
            "filing_date": filing_date,
            "status": "error",
            "latency_s": round(latency, 3),
            "tok_s": 0.0,
            "error": str(exc)[:300],
        }


def score_llm(
    diffs_df: pd.DataFrame,
    out_jsonl: Path,
    base_url: str = "http://127.0.0.1:8080",
    model: str = "gemma-4-12b-abliterated",
    timeout: float = 120.0,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Layer 3: score filing diffs via llama-server JSON schema with resumable append-only JSONL."""
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    prior_df = load_llm_scores_jsonl(out_jsonl)
    ok_acc = (
        set(prior_df.loc[prior_df["llm_status"] == "ok", "accession"].astype(str))
        if not prior_df.empty
        else set()
    )
    pending = diffs_df.loc[~diffs_df["accession"].astype(str).isin(ok_acc)].reset_index(drop=True)

    if not pending.empty:
        console = Console()
        is_tty = console.is_terminal
        recent: collections.deque[dict[str, str]] = collections.deque(maxlen=12)
        own_client = client is None
        http_client = client if client is not None else httpx.Client(timeout=timeout)
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        task = progress.add_task(f"LLM {model}", total=len(pending))

        try:
            with open(out_jsonl, "a", encoding="utf-8") as log_f:
                if is_tty:
                    with Live(
                        Group(progress, _build_llm_table(recent)),
                        console=console,
                        refresh_per_second=4,
                    ) as live:
                        for rec in pending.itertuples(index=False):
                            result = _score_one_llm(http_client, endpoint, model, rec)
                            log_f.write(json.dumps(result) + "\n")
                            log_f.flush()
                            recent.append(
                                {
                                    "symbol": result["symbol"],
                                    "form": result["form"],
                                    "date": result["filing_date"],
                                    "risk": f"{result['risk_delta']:+.2f}" if result["status"] == "ok" else "—",
                                    "guide": f"{result['guidance_tone']:+.2f}" if result["status"] == "ok" else "—",
                                    "nov": f"{result['novelty']:.2f}" if result["status"] == "ok" else "—",
                                    "tok_s": f"{result['tok_s']:.1f}",
                                    "latency": f"{result['latency_s']:.2f}s",
                                    "status": result["status"],
                                }
                            )
                            progress.advance(task)
                            live.update(Group(progress, _build_llm_table(recent)))
                else:
                    for idx, rec in enumerate(pending.itertuples(index=False), start=1):
                        result = _score_one_llm(http_client, endpoint, model, rec)
                        log_f.write(json.dumps(result) + "\n")
                        log_f.flush()
                        if result["status"] == "ok":
                            print(
                                f"[llm {idx}/{len(pending)}] {result['symbol']} {result['form']} "
                                f"{result['filing_date']} risk={result['risk_delta']:+.2f} "
                                f"guide={result['guidance_tone']:+.2f} nov={result['novelty']:.2f} "
                                f"{result['tok_s']:.1f}tok/s {result['latency_s']:.2f}s ok"
                            )
                        else:
                            print(
                                f"[llm {idx}/{len(pending)}] {result['symbol']} {result['form']} "
                                f"{result['filing_date']} error={result['error']}"
                            )
        finally:
            if own_client:
                http_client.close()

    all_df = load_llm_scores_jsonl(out_jsonl)
    ok_only = all_df.loc[all_df["llm_status"] == "ok"].copy()
    target_acc = set(diffs_df["accession"].astype(str))
    return ok_only.loc[ok_only["accession"].astype(str).isin(target_acc)].reset_index(drop=True)

"""Concurrency thread-safety and offline UI static audit tests (Phase 7)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from yubiprice.api import app
from yubiprice.batch import clear_schedule_cache
from yubiprice.marketdata import generate_synthetic_bonds


def test_api_concurrent_requests_match_sequential_identically(repo_root: Path) -> None:
    """Concurrent TestClient /batch and /price calls yield bit-identical outputs to sequential."""
    clear_schedule_cache()
    cases = generate_synthetic_bonds(40, seed=7171)
    sample_bond = json.loads(
        (repo_root / "data" / "sample" / "sample_bond.json").read_text("utf-8")
    )
    batch_payload = {
        "items": [
            {
                "bond": c.bond.model_dump(mode="json"),
                "settlement_date": c.settlement_date.isoformat(),
                "yield_rate": float(c.yield_rate),
            }
            for c in cases
        ]
    }
    price_payload = {
        "bond": sample_bond,
        "settlement_date": "2025-04-10",
        "yield_rate": "0.0725",
    }

    with TestClient(app) as client:
        seq_batch = client.post("/batch", json=batch_payload)
        assert seq_batch.status_code == 200
        expected_hash = seq_batch.json()["golden_hash"]

        seq_price = client.post("/price", json=price_payload)
        assert seq_price.status_code == 200
        expected_clean = seq_price.json()["clean_price"]

        def _worker(idx: int) -> tuple[int, str, str]:
            c_local = TestClient(app)
            if idx % 2 == 0:
                r = c_local.post("/batch", json=batch_payload)
                assert r.status_code == 200
                return idx, "batch", str(r.json()["golden_hash"])
            r2 = c_local.post("/price", json=price_payload)
            assert r2.status_code == 200
            return idx, "price", str(r2.json()["clean_price"])

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(24)))

    for _, kind, val in results:
        if kind == "batch":
            assert val == expected_hash
        else:
            assert val == expected_clean


def test_offline_ui_html_has_no_external_urls_or_raw_innerhtml(repo_root: Path) -> None:
    """GET / serves ui/index.html containing zero external http/https resources or raw innerHTML."""
    ui_path = repo_root / "ui" / "index.html"
    assert ui_path.exists()
    html = ui_path.read_text(encoding="utf-8")

    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert resp.text == html

    # Allow only W3C SVG DOM XML namespace URI string (never fetched over network).
    lowered = html.lower().replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in lowered
    assert "https://" not in lowered
    assert "@import" not in lowered
    assert ".innerhtml" not in lowered
    assert re.search(r"<svg\b", html.lower()) is not None

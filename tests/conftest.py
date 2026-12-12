"""Shared test setup. FUNDLENS tests never reach FRED: the 3-month T-bill series is replaced by a fixed synthetic
one (5.0% before 2022, 4.0% after)."""
import pytest

SYNTH_TBILL = [{"date": f"{y}-{m:02d}-01", "value": 5.0 if y < 2022 else 4.0}
               for y in range(2000, 2027) for m in range(1, 13)]


@pytest.fixture(autouse=True)
def _offline_tbill(request, monkeypatch):
    if "fundlens" not in request.node.nodeid:
        return
    from zenith.fundlens import view_rolling
    monkeypatch.setattr(view_rolling, "_fred_tbill", lambda: SYNTH_TBILL)

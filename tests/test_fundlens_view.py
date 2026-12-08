"""Headless render checks for RESEARCH / FUNDLENS (synthetic demo data only)."""
import pytest
from streamlit.testing.v1 import AppTest


def _app(n: int) -> AppTest:
    """Render the page with the demo toggle on, but the demo export cut down to ``n`` funds."""
    at = AppTest.from_string("\n".join([
        "from zenith.fundlens import demo, view",
        f"view.demo_files = lambda: demo.demo_files(n={n})",
        "view.render()",
    ]), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("n", [16, 3, 1])
def test_fundlens_renders_for_large_and_small_lists(n):
    _app(n)

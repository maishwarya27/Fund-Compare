"""Phase 8 UX Polish tests verifying accessibility, mobile layout, neutral diffs, and no-results states."""

from pathlib import Path

from src.server import create_app


def test_phase8_ux_elements_present_in_served_html(tmp_path: Path):
    client = create_app(status_path=tmp_path / "scheduler_status.json").test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    # Dark theme + mobile overflow protection (EC-45)
    assert 'class="dark"' in html
    assert "overflow-x-hidden" in html
    assert "break-words" in html

    # Beginner prompts & quick navigation
    assert "prompt-pill" in html
    assert 'aria-label="Quick section navigation"' in html

    # Dedicated no-results / guardrail panel & recovery action
    assert 'id="no-results-panel"' in html
    assert 'id="no-results-recovery-btn"' in html

    # Selection validation hint & Clear reset
    assert 'id="selection-hint"' in html
    assert 'id="clear-btn"' in html

    # Neutral difference indicators (no better/worse rankings)
    assert "Calculated Difference (Python)" in html
    assert "Differs" in html

    # Accessible loading indicator & non-zero Not Available handling
    assert "aria-busy" in html
    assert "Not Available" in html
    assert "parseHoldings" in html

    # Source attribution, last updated date, scheduler status, and disclaimer compliance
    assert 'id="ai-sources-bar"' in html
    assert "Last Updated Date" in html
    assert 'id="sched-recent-log"' in html
    assert "Not investment advice." in html

    # Interactive query-vs-card sync, XSS-safe summary formatting, Agentic AI Q&A & Custom Links
    assert "querySpecifiesFunds" in html
    assert "formatSafeSummaryHtml" in html
    assert 'id="agent-query-form"' in html
    assert 'id="add-link-form"' in html
    assert "we are not advising you to buy them" in html

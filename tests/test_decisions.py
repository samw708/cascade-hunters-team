"""The decision log is part of the deliverable, so it is tested like code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from decisions_gate import check


def test_decision_log_passes_its_gate():
    assert check() == []


def test_gate_catches_a_missing_if_wrong():
    bad = "## D-001 — x\n*2026-12-15 · S · active*\n\n**Decision.** a\n\n**Why.** b\n"
    assert any("If wrong" in e for e in check(bad))


def test_gate_catches_a_dangling_supersede():
    bad = ("## D-001 — x\n*2026-12-15 · S · superseded by D-009*\n\n"
           "**Decision.** a\n\n**Why.** b\n\n**If wrong.** c\n")
    assert any("does not exist" in e for e in check(bad))

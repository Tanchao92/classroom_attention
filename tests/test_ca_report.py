"""Regression tests for ca.py report output (stderr leak fix)."""
import sys

import pytest


def test_output_report_does_not_leak_stderr(monkeypatch):
    """output_report must not leave sys.stderr redirected to devnull.

    Regression test for the bug where main() did
    `sys.stderr = open(os.devnull, 'w')` before printing the report and
    never restored it, leaking past program exit.
    """
    # Skip the heavy EyeDetector/StudentStateTracker init — output_report
    # only needs self.print_report, which delegates to reporter.print_report.
    from ca import ClassroomAttentionMonitor

    monitor = object.__new__(ClassroomAttentionMonitor)
    monitor.attention_records = []

    original_stderr = sys.stderr
    # Empty summary + None df: exercises the print + skip-CSV path without
    # needing temp files or valid report data.
    monitor.output_report(df=None, summary={}, config=None)

    assert sys.stderr is original_stderr, \
        "sys.stderr was mutated by output_report (stderr leak)"


def test_main_does_not_suppress_stderr_after_run(monkeypatch, tmp_path):
    """main() should not redirect sys.stderr and leave it redirected.

    Guards against re-introducing the leaked `sys.stderr = open(devnull)`
    line in main()'s report-output section.
    """
    from ca import main as ca_main
    import ca

    # Stub the heavy EyeDetector so ClassroomAttentionMonitor.__init__ stays fast.
    monkeypatch.setattr(ca, "EyeDetector", lambda *a, **k: None)
    # Force the monitor to short-circuit: stub process() to return (None, {})
    # so main() proceeds straight to output_report and exits cleanly.
    monkeypatch.setattr(ca.ClassroomAttentionMonitor, "process",
                        lambda self, *a, **k: (None, {}))

    # Point video_path at a real file so the existence check passes.
    fake_video = tmp_path / "fake.mp4"
    fake_video.write_bytes(b"")
    monkeypatch.setattr(sys, "argv",
                        ["ca.py", str(fake_video), "--config", "nonexistent.yaml"])

    original_stderr = sys.stderr
    try:
        ca_main()
    except SystemExit:
        pass

    assert sys.stderr is original_stderr, \
        "main() leaked a sys.stderr redirection to devnull"

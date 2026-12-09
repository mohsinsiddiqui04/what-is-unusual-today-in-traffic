"""Tests for traffic_anomaly.viz.check that need no browser (the browser run itself is a manual check, see the module docstring)."""

import io

from PIL import Image

from traffic_anomaly.viz import check


def png(color, box=None, box_color=(255, 255, 255)):
    img = Image.new("RGB", (100, 100), color)
    if box:
        img.paste(box_color, box)
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


def test_changed_pct_counts_the_different_pixels():
    base = png((20, 20, 20))
    assert check.changed_pct(base, base) == 0.0
    assert check.changed_pct(base, png((20, 20, 20), box=(0, 0, 50, 20))) == 10.0       # 50 x 20 of 100 x 100 pixels
    assert check.changed_pct(base, png((25, 25, 25))) == 0.0                              # tiny brightness noise is ignored


def test_cli_without_a_page_is_an_error_not_a_crash(tmp_path, capsys):
    assert check.main([str(tmp_path / "missing.html")]) == 1
    assert "error:" in capsys.readouterr().err

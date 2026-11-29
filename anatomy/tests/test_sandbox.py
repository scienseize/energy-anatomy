from anatomy.sandbox import build


def test_sandbox_export_covers_the_grid():
    out = build()
    assert len({s["config"] for s in out["swaps"]}) == 18
    for s in out["swaps"]:
        assert s["substitution"] in out["substitutions"]
        # The saving is the drop in total energy (medians over passes, so allow a little slack).
        assert abs((1 - s["e_total_sub_j"] / s["e_total_base_j"]) * 100 - s["delta_pct_med"]) < 1.0

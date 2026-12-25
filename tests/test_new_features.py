"""The 0.3 features: Prism projects, transforms, standard curves, the adviser."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from biostat import analyses as A
from biostat import transforms as T
from biostat.adviser import advise

# A dose-response set whose answer is known exactly.
LOGX = np.array([0.893, 1.194, 1.495, 1.796, 2.097, 2.398, 2.699, 3.000])
REP = np.array([[78., 76., 80.], [68., 70., 66.], [56., 54., 58.],
                [44., 46., 42.], [33., 31., 35.], [24., 26., 22.],
                [17., 15., 19.], [12., 14., 10.]])[::-1]


def test_ic50_linear_matches_scipy():
    x = np.repeat(LOGX, 3)
    y = REP.reshape(-1)
    ref = stats.linregress(x, y)
    report, fit = A.ic50_linear([("logc", x), ("inhib", y)], x_is_log=True)
    assert fit["slope"] == pytest.approx(ref.slope)
    assert fit["intercept"] == pytest.approx(ref.intercept)
    assert fit["r2"] == pytest.approx(ref.rvalue ** 2)
    assert fit["ic50"] == pytest.approx(10 ** ((50 - ref.intercept) / ref.slope))
    assert "95% CI of IC50" in report


def test_ic50_warns_when_fifty_percent_is_not_bracketed():
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([5.0, 10.0, 15.0])          # never reaches 50
    report, fit = A.ic50_linear([("logc", x), ("y", y)], x_is_log=True)
    assert "OUTSIDE the range" in report


def test_standard_curve_recovers_a_known_line():
    sx = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    sy = 0.9060 * sx + 0.0650                # the user's quercetin curve
    unknown = np.array([0.5705, 0.5666])
    out = A.standard_curve([("Q", sx), ("A", sy), ("ext", unknown)])
    expected = (0.5705 - 0.0650) / 0.9060
    assert f"{expected:.6g}"[:5] in out


def test_standard_curve_flags_readings_off_the_curve():
    sx = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    sy = 0.9 * sx + 0.05
    out = A.standard_curve([("Q", sx), ("A", sy), ("ext", np.array([5.0]))])
    assert "OUTSIDE the standards" in out


def test_percent_inhibition_direction():
    """A sample absorbing half as much as the control is 50% inhibition."""
    out, cols = A.percent_inhibition(
        [("ctrl", np.array([1.0, 1.0])), ("s", np.array([0.5, 0.5]))])
    assert list(cols.values())[0] == pytest.approx([50.0, 50.0])


def test_average_across_columns_handles_a_missing_replicate():
    frame = pd.DataFrame({"a": ["1", "2"], "b": ["3", ""], "c": ["5", "6"]})
    out = T.average_across_columns(frame, ["a", "b", "c"], 3, ["mean", "n"])
    mean = list(out.values())[0]
    assert mean[0] == pytest.approx(3.0)      # (1+3+5)/3
    assert mean[1] == pytest.approx(4.0)      # (2+6)/2, the blank skipped
    assert list(out.values())[1][1] == 2


def test_average_down_rows():
    frame = pd.DataFrame({"a": ["1", "3", "10", "20"]})
    out = T.average_down_rows(frame, ["a"], 2, ["mean"])
    assert list(out.values())[0] == pytest.approx([2.0, 15.0])


def test_average_by_label():
    frame = pd.DataFrame({"id": ["A", "A", "B"], "v": ["2", "4", "9"]})
    out, order = T.average_by_label(frame, "id", ["v"], ["mean"])
    assert order == ["A", "B"]
    assert list(out.values())[0] == pytest.approx([3.0, 9.0])


def test_normalise_to_control_both_directions():
    frame = pd.DataFrame({"c": ["10", "10"], "s": ["4", "6"]})
    inh = T.normalise_to_control(frame, ["s"], "c", None, True)
    assert list(inh.values())[0] == pytest.approx([60.0, 40.0])
    pct = T.normalise_to_control(frame, ["s"], "c", None, False)
    assert list(pct.values())[0] == pytest.approx([40.0, 60.0])


def test_transforms_turn_impossible_values_into_blanks():
    frame = pd.DataFrame({"a": ["10", "0", "-5"]})
    out = T.transform(frame, ["a"], "log10(Y)")
    vals = list(out.values())[0]
    assert vals[0] == pytest.approx(1.0)
    assert np.isnan(vals[1]) and np.isnan(vals[2])


# ------------------------------------------------------------ the adviser
def _g(**kw):
    return [(k, np.asarray(v, float)) for k, v in kw.items()]


def test_adviser_refuses_tiny_groups():
    out = advise(_g(a=[1, 2], b=[3, 4]))
    assert "No test" in out and "fewer than 3" in out


def test_adviser_picks_welch_when_spread_differs():
    rng = np.random.default_rng(0)
    out = advise(_g(Control=rng.normal(10, 1, 12), Treated=rng.normal(10, 9, 12),
                    Other=rng.normal(11, 1, 12)), paired=False)
    assert "Welch ANOVA" in out and "Games-Howell" in out


def test_adviser_picks_dunnett_when_a_control_is_named():
    """Well-behaved data with a column called Control should get Dunnett.

    Fixed values, not random ones: a random draw occasionally fails the
    normality check, which would send the adviser down a different branch and
    make this test flap.
    """
    out = advise(_g(**{"Control": [10.1, 9.8, 10.3, 9.9, 10.2, 10.0, 9.7, 10.4],
                       "Low dose": [12.1, 11.8, 12.3, 11.9, 12.2, 12.0, 11.7, 12.4],
                       "High dose": [14.1, 13.8, 14.3, 13.9, 14.2, 14.0, 13.7, 14.4]}),
                 paired=False)
    assert "Dunnett" in out and "One-way ANOVA" in out


def test_adviser_asks_about_pairing_for_two_columns():
    rng = np.random.default_rng(2)
    out = advise(_g(before=rng.normal(10, 1, 10), after=rng.normal(11, 1, 10)))
    assert "IF INDEPENDENT" in out and "IF PAIRED" in out


def test_adviser_spots_a_concentration_series():
    conc = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    resp = np.array([2.0, 9.0, 30.0, 61.0, 85.0, 95.0])
    out = advise([("Conc (M)", conc), ("% inhibition", resp)])
    assert "Dose-response" in out and "IC50" in out


def test_adviser_always_offers_a_caveat():
    out = advise(_g(a=[1, 2, 3, 4, 5, 6], b=[2, 3, 4, 5, 6, 7],
                    c=[3, 4, 5, 6, 7, 8]), paired=False)
    assert "NOT SURE?" in out


def test_adviser_warns_about_small_groups():
    out = advise(_g(a=[1, 2, 3, 4, 5], b=[2, 3, 4, 5, 6], c=[3, 4, 5, 6, 7]),
                 paired=False)
    assert "almost no power" in out


def test_methods_sentence_describes_what_ran():
    g = _g(Control=[1, 2, 3, 4, 5], Treated=[6, 7, 8, 9, 10],
           Other=[2, 3, 4, 5, 6])
    rep = A.anova_one(g, "dunnett")
    s = A.methods_sentence("one-way anova", rep, "0.3.0", "1.18", "0.7")
    assert "one-way analysis of variance" in s and "Dunnett" in s
    assert "BioStat Studio 0.3.0" in s

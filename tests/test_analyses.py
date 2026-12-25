"""Every analysis must run, and its numbers must match the library directly."""
import numpy as np
import pytest
from scipy import stats

from biostat import analyses as A

G1 = np.array([12.1, 13.4, 11.8, 12.9, 13.1, 12.5])
G2 = np.array([15.2, 14.8, 16.1, 15.5, 14.9, 15.8])
G3 = np.array([18.4, 19.1, 17.8, 18.9, 18.2, 18.6])
G4 = np.array([13.9, 14.2, 13.1, 14.6, 13.5, 14.0])
GROUPS = [("Control", G1), ("Low", G2), ("High", G3), ("Vehicle", G4)]
X = np.arange(1.0, 12.0)
Y = np.array([2.1, 3.9, 6.2, 7.8, 10.3, 11.9, 14.2, 15.8, 18.4, 19.9, 22.3])
DX = np.array([1e-8, 3.16e-8, 1e-7, 3.16e-7, 1e-6, 3.16e-6, 1e-5, 3.16e-5])
DY = np.array([3.2, 7.9, 18.4, 39.6, 62.1, 81.3, 91.7, 96.4])


def test_descriptives_matches_numpy():
    out = A.descriptives([("Control", G1)])
    assert f"{G1.mean():.6g}" in out
    assert f"{G1.std(ddof=1):.6g}" in out


def test_normality_matches_scipy():
    W, p = stats.shapiro(G1)
    out = A.normality([("Control", G1)])
    assert f"{W:.5f}" in out


def test_ttest_matches_scipy():
    r = stats.ttest_ind(G1, G2)
    assert f"{r.statistic:.4f}" in A.ttest_two(GROUPS[:2], False, False)
    rw = stats.ttest_ind(G1, G2, equal_var=False)
    assert f"{rw.statistic:.4f}" in A.ttest_two(GROUPS[:2], True, False)
    rp = stats.ttest_rel(G1, G2)
    assert f"{rp.statistic:.4f}" in A.ttest_two(GROUPS[:2], False, True)


def test_anova_matches_scipy():
    f = stats.f_oneway(G1, G2, G3, G4)
    out = A.anova_one(GROUPS, "tukey")
    assert f"{f.statistic:.4f}" in out
    tk = stats.tukey_hsd(G1, G2, G3, G4)
    assert f"{tk.statistic[0, 1]:.5g}" in out


def test_dunnett_runs_and_reports_every_group():
    out = A.anova_one(GROUPS, "dunnett")
    for name in ("Low vs Control", "High vs Control", "Vehicle vs Control"):
        assert name in out


def test_kruskal_matches_scipy():
    h = stats.kruskal(G1, G2, G3, G4)
    assert f"{h.statistic:.4f}" in A.kruskal(GROUPS)


def test_regression_matches_scipy():
    r = stats.linregress(X, Y)
    out = A.regression([("X", X), ("Y", Y)])
    assert f"{r.slope:.6g}" in out
    assert f"{r.rvalue ** 2:.6f}" in out


def test_correlation_matches_scipy():
    r = stats.pearsonr(X, Y)
    assert f"{r.statistic:.6f}" in A.correlation([("X", X), ("Y", Y)], False)
    s = stats.spearmanr(X, Y)
    assert f"{s.statistic:.6f}" in A.correlation([("X", X), ("Y", Y)], True)


def test_ic50_recovers_a_known_curve():
    """Build data from known parameters and check the fit finds them again."""
    true = (0.0, 100.0, -6.0, 1.0)
    lx = np.linspace(-9, -3, 13)
    y = A.four_pl(lx, *true)
    report, fit = A.fit_ic50([("logC", lx), ("resp", y)], x_is_log=True)
    assert fit is not None
    assert fit["popt"][2] == pytest.approx(-6.0, abs=1e-6)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-9)


def test_ic50_on_real_shaped_data():
    report, fit = A.fit_ic50([("Conc", DX), ("Inhib", DY)], x_is_log=False)
    assert fit is not None and fit["r2"] > 0.99
    assert "IC50 / EC50" in report


def test_two_way_runs():
    out = A.anova_two(GROUPS, 2)
    assert "TWO-WAY ANOVA" in out and "interaction" in out.lower()


def test_two_way_rejects_uneven_blocks():
    assert "do not divide evenly" in A.anova_two(GROUPS, 4)


def test_qpcr_direction_and_value():
    """A target 2 cycles later in the treated group means a 4-fold decrease."""
    tt = np.array([22.0, 22.0, 22.0, 22.0])
    rt = np.array([18.0, 18.0, 18.0, 18.0])
    tc = np.array([20.0, 20.0, 20.0, 20.1])
    rc = np.array([18.0, 18.0, 18.0, 18.0])
    out = A.qpcr([("tt", tt), ("rt", rt), ("tc", tc), ("rc", rc)])
    assert "0.26" in out or "0.25" in out        # roughly 2^-2


def test_mannwhitney_and_wilcoxon_match_scipy():
    u = stats.mannwhitneyu(G1, G2, alternative="two-sided")
    assert f"{u.statistic:.1f}" in A.mannwhitney(GROUPS[:2])
    w = stats.wilcoxon(G1, G2)
    assert f"{w.statistic:.1f}" in A.wilcoxon(GROUPS[:2])


def test_paired_tests_refuse_mismatched_lengths():
    short = [("a", G1), ("b", G2[:4])]
    assert "same number" in A.ttest_two(short, False, True)
    assert "paired values" in A.wilcoxon(short)


def test_p_formatting():
    assert A.fmt_p(0.00001) == "< 0.0001"
    assert A.fmt_p(0.0321) == "0.0321"
    assert A.stars(0.00001).strip() == "****"
    assert A.stars(0.4).strip() == "ns"

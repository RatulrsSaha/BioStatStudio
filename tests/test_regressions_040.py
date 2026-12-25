"""Bugs that shipped in 0.3.0. Each test here fails on that version."""
import numpy as np
import pytest
from scipy import stats

from biostat import analyses as A
from biostat import figures as F
from biostat.adviser import advise
from biostat.datamodel import SheetModel

# Invented demo groups: a control, a wide-spread reference, and two doses.
DEMO = [("Vehicle control", np.array([12, 15, 11, 14, 13.])),
        ("Reference drug", np.array([70, 85, 110, 78, 120.])),
        ("Test compound 50 mg/kg", np.array([30, 34, 28, 33, 31.])),
        ("Test compound 100 mg/kg", np.array([48, 52, 45, 55, 50.]))]


def test_welch_anova_runs_and_matches_pingouin():
    import pingouin as pg
    out = A.welch_anova(DEMO)
    long = A._long(DEMO)
    assert f"{pg.welch_anova(data=long, dv='value', between='group').iloc[0]['F']:.4f}" in out
    # scipy's Games-Howell P values agree with pingouin's.
    gh = stats.tukey_hsd(*[x for _, x in DEMO], equal_var=False)
    pw = pg.pairwise_gameshowell(data=long, dv="value", between="group")
    ours = sorted(gh.pvalue[np.triu_indices(4, 1)])
    assert ours == pytest.approx(sorted(pw["pval"]), abs=1e-4)


def test_blank_cell_does_not_shift_the_rows_below_it():
    m = SheetModel(5, 2)
    for r, (x, y) in enumerate([("0", ""), ("6.25", "0.361"), ("12.5", "0.4146")]):
        m.df.iat[r, 0], m.df.iat[r, 1] = x, y
    y = m.numeric_rows(1)
    assert np.isnan(y[0]) and y[1] == 0.361 and len(y) == 5


def test_single_reading_interval_includes_its_own_error():
    x = np.array([0, 25, 50, 100, 200.]); y = np.array([.33, .47, .61, .89, 1.43])
    line = A._inverse_prediction(x, y, 0.64)
    one = A._inverse_prediction(x, y, 0.64, n_unknown_reps=1)
    out = A.standard_curve([("c", x), ("a", y), ("u", np.array([0.64]))])
    assert one["se"] > 1.5 * line["se"]
    assert f"{one['lo']:.4g} to {one['hi']:.4g}" in out


def test_methods_sentence_does_not_claim_checks_nobody_ran():
    rep = A.anova_one(DEMO, "dunnett")
    s = A.methods_sentence("one-way anova", rep, "0.4.0", "1.18", "0.7")
    assert "Shapiro" not in s and "Levene" not in s and "SEM" not in s


def test_prism_style_really_uses_square_markers():
    from matplotlib.figure import Figure
    g = [("x", np.array([1, 2, 3.])), ("y", np.array([2, 4, 6.1]))]
    ax = F.draw(Figure(), g, F.FigureOptions(kind="xy", style="Prism classic"))
    assert len(ax.collections[0].get_paths()[0].vertices) <= 6      # square, not circle


def test_adviser_is_not_fooled_by_names():
    four = [(f"Fraction {i}", np.array([1, 2, 3, 4, 5, 6.]) + i) for i in range(4)]
    assert "qPCR" not in advise(four)
    two = [("Low dose", np.array([15.2, 14.8, 16.1, 15.5, 14.9, 15.8])),
           ("High dose", np.array([18.4, 19.1, 17.8, 18.9, 18.2, 18.6]))]
    assert "Dose-response" not in advise(two, paired=False)

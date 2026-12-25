"""Ready-made scripts for the Python tab.

Each one is ordinary Python: it reads the sheet through `df`, runs a published
test from scipy, statsmodels, pingouin or scikit-posthocs, and prints the
answer. <<NAMES>> in double angle brackets are replaced with the real column
names of the sheet, so a template usually runs as it is.

To add your own, copy an entry in TEMPLATES: (menu group, title, code).
"""
from __future__ import annotations

import re

from . import calibration as C
from .datamodel import _to_float

_INHIB = re.compile(r"inhib", re.I)

TEMPLATES = [
# ------------------------------------------------------------------ start
("Start here", "Look at the data", '''
# LOOK AT THE DATA
# df  = this page's sheet, numbers only (text becomes NaN)
# raw = the same sheet exactly as typed, with row names and other text
print(raw.head(12).to_string())

print("\\nRows and columns:", df.shape)
print("Empty cells in each column:")
print(df.isna().sum().to_string())
'''),

("Start here", "Mean, SD and SEM of each column", '''
# MEAN, SD, SEM AND %CV OF EACH COLUMN
columns = <<GROUPS>>          # change these to use other columns

data = df[columns]
summary = pd.DataFrame({
    "n":    data.count(),
    "mean": data.mean(),
    "SD":   data.std(),       # spread of your readings (n - 1)
    "SEM":  data.sem(),       # uncertainty of the mean
})
summary["%CV"] = 100 * summary["SD"] / summary["mean"]
print(summary.round(4).to_string())
'''),

("Start here", "Check normality and equal variance", '''
# WHICH TEST FITS? CHECK THE ASSUMPTIONS FIRST
columns = <<GROUPS>>

groups = [df[c].dropna() for c in columns]      # one list of numbers per column

print("Shapiro-Wilk (P > 0.05: no sign the data are not normal)")
for name, g in zip(columns, groups):
    if len(g) >= 3:
        print(f"  {name}: P = {stats.shapiro(g).pvalue:.4f}  (n = {len(g)})")

if len(groups) > 1:
    p = stats.levene(*groups).pvalue            # Brown-Forsythe version (median)
    print(f"\\nLevene test for equal spread: P = {p:.4f}")
    print("Equal spread is reasonable." if p > 0.05 else
          "The spread differs: use a Welch test.")
print("\\nWith n below about 6 these checks miss real problems, so also look at a graph.")
'''),

# ------------------------------------------------------------- two groups
("Compare two groups", "Unpaired t test (Welch and Student)", '''
# UNPAIRED t TEST: two separate groups, such as control and treated
group_a, group_b = <<A>>, <<B>>

a, b = df[group_a].dropna(), df[group_b].dropna()

welch   = stats.ttest_ind(a, b, equal_var=False)    # safe when the spread differs
student = stats.ttest_ind(a, b, equal_var=True)     # assumes equal spread
low, high = welch.confidence_interval()

print(f"{group_a}: {a.mean():.4g} +/- {a.std():.4g} (SD, n = {len(a)})")
print(f"{group_b}: {b.mean():.4g} +/- {b.std():.4g} (SD, n = {len(b)})")
print(f"Difference: {a.mean() - b.mean():.4g}, 95% CI {low:.4g} to {high:.4g}")
print(f"Welch   t = {welch.statistic:.4f}, df = {welch.df:.2f}, P = {welch.pvalue:.4g}")
print(f"Student t = {student.statistic:.4f}, df = {student.df:.0f}, P = {student.pvalue:.4g}")
print("Choose one before you look at the P values, and report that one.")
'''),

("Compare two groups", "Paired t test", '''
# PAIRED t TEST: the same animal or sample measured twice (before and after)
before, after = <<A>>, <<B>>

pairs = df[[before, after]].dropna()        # keeps each pair on its own row
r = stats.ttest_rel(pairs[before], pairs[after])
low, high = r.confidence_interval()

print(f"{len(pairs)} pairs")
print(f"Mean difference: {(pairs[before] - pairs[after]).mean():.4g}, "
      f"95% CI {low:.4g} to {high:.4g}")
print(f"t = {r.statistic:.4f}, df = {r.df}, P = {r.pvalue:.4g}")
'''),

("Compare two groups", "Mann-Whitney test", '''
# MANN-WHITNEY: two separate groups that are not normal
group_a, group_b = <<A>>, <<B>>

a, b = df[group_a].dropna(), df[group_b].dropna()
r = stats.mannwhitneyu(a, b, alternative="two-sided")

print(f"Median {group_a}: {a.median():.4g} (n = {len(a)})")
print(f"Median {group_b}: {b.median():.4g} (n = {len(b)})")
print(f"U = {r.statistic:.1f}, P = {r.pvalue:.4g}")
if min(len(a), len(b)) <= 3:
    print("Note: with 3 per group P can never go below 0.10.")
'''),

("Compare two groups", "Wilcoxon signed-rank test", '''
# WILCOXON: the same subject measured twice, when differences are not normal
before, after = <<A>>, <<B>>

pairs = df[[before, after]].dropna()
r = stats.wilcoxon(pairs[before], pairs[after])

print(f"{len(pairs)} pairs, median difference "
      f"{(pairs[before] - pairs[after]).median():.4g}")
print(f"W = {r.statistic:.1f}, P = {r.pvalue:.4g}")
if len(pairs) <= 5:
    print("Note: with 5 pairs or fewer P can never go below 0.05.")
'''),

("Compare two groups", "One-sample t test", '''
# ONE-SAMPLE t TEST: is the mean different from a known value?
column = <<A>>
known_value = 0               # the value to compare with, such as a label claim

x = df[column].dropna()
r = stats.ttest_1samp(x, known_value)
low, high = r.confidence_interval()

print(f"Mean of {column}: {x.mean():.4g} (n = {len(x)})")
print(f"Difference from {known_value}: 95% CI {low:.4g} to {high:.4g}")
print(f"t = {r.statistic:.4f}, df = {r.df}, P = {r.pvalue:.4g}")
'''),

# -------------------------------------------------------- several groups
("Compare three or more groups", "One-way ANOVA with Tukey (all pairs)", '''
# ONE-WAY ANOVA, THEN TUKEY: compares every group with every other
columns = <<GROUPS>>

groups = [df[c].dropna() for c in columns]
f = stats.f_oneway(*groups)
df_within = sum(len(g) for g in groups) - len(groups)
print(f"ANOVA: F({len(groups) - 1}, {df_within}) = {f.statistic:.4f}, P = {f.pvalue:.4g}\\n")

tukey = stats.tukey_hsd(*groups)
ci = tukey.confidence_interval()
for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        print(f"{columns[i]} vs {columns[j]}")
        print(f"   difference {tukey.statistic[i, j]:.4g}, "
              f"95% CI {ci.low[i, j]:.4g} to {ci.high[i, j]:.4g}, "
              f"adjusted P = {tukey.pvalue[i, j]:.4g}")
'''),

("Compare three or more groups", "One-way ANOVA with Dunnett (each vs control)", '''
# ONE-WAY ANOVA, THEN DUNNETT: compares every dose with the control only
control = <<A>>
treated = <<REST>>

groups = [df[c].dropna() for c in treated]
ctrl = df[control].dropna()
f = stats.f_oneway(ctrl, *groups)
print(f"ANOVA: F = {f.statistic:.4f}, P = {f.pvalue:.4g}\\n")

# The adjusted P comes from a simulation; a fixed random_state repeats it exactly.
d = stats.dunnett(*groups, control=ctrl, random_state=0)
ci = d.confidence_interval()
for i, name in enumerate(treated):
    print(f"{name} vs {control}")
    print(f"   difference {groups[i].mean() - ctrl.mean():.4g}, "
          f"95% CI {ci.low[i]:.4g} to {ci.high[i]:.4g}, adjusted P = {d.pvalue[i]:.4g}")
'''),

("Compare three or more groups", "Welch ANOVA with Games-Howell (unequal spread)", '''
# WELCH ANOVA, THEN GAMES-HOWELL: normal data, but the spread differs
columns = <<GROUPS>>

# "long" format: one row per reading, with a column saying which group it is
long = df[columns].melt(var_name="group", value_name="value").dropna()
print(pg.welch_anova(data=long, dv="value", between="group").round(4).to_string(index=False))

groups = [df[c].dropna() for c in columns]
gh = stats.tukey_hsd(*groups, equal_var=False)      # this option IS Games-Howell
print()
for i in range(len(columns)):
    for j in range(i + 1, len(columns)):
        print(f"{columns[i]} vs {columns[j]}: difference {gh.statistic[i, j]:.4g}, "
              f"adjusted P = {gh.pvalue[i, j]:.4g}")
'''),

("Compare three or more groups", "Kruskal-Wallis with Dunn (not normal)", '''
# KRUSKAL-WALLIS, THEN DUNN: three or more groups that are not normal
import scikit_posthocs as sp

columns = <<GROUPS>>
groups = [df[c].dropna() for c in columns]

h = stats.kruskal(*groups)
print(f"Kruskal-Wallis: H = {h.statistic:.4f}, df = {len(groups) - 1}, P = {h.pvalue:.4g}\\n")

long = df[columns].melt(var_name="group", value_name="value").dropna()
dunn = sp.posthoc_dunn(long, val_col="value", group_col="group", p_adjust="holm")
print("Dunn, adjusted P (Holm):")
print(dunn.loc[columns, columns].round(4).to_string())
'''),

("Compare three or more groups", "Two-way ANOVA", '''
# TWO-WAY ANOVA: two factors at once, such as drug and day
# Each column is one level of factor B. The rows are split into equal blocks,
# one block for each level of factor A.
columns  = <<GROUPS>>
levels_a = ["A1", "A2"]       # factor A from top to bottom, such as ["Day 1", "Day 7"]

block = df[columns].dropna()
per_level = len(block) // len(levels_a)
if per_level < 2 or len(block) % len(levels_a):
    print(f"{len(block)} complete rows do not split into {len(levels_a)} equal "
          "blocks of 2 or more. Change levels_a, or check for empty cells.")
else:
    block = block.assign(A=np.repeat(levels_a, per_level))
    long = block.melt(id_vars="A", var_name="B", value_name="value")
    print(long.groupby(["A", "B"])["value"].agg(["count", "mean", "std"]).round(4).to_string())
    print()
    print(pg.anova(data=long, dv="value", between=["A", "B"], detailed=True)
          .round(4).to_string(index=False))
    print("\\nRead 'A * B' first: a small P means the effect of B depends on A.")
'''),

# ----------------------------------------------------------- relationship
("Relationship between X and Y", "Correlation (Pearson and Spearman)", '''
# CORRELATION: do two measurements rise and fall together?
x_name, y_name = <<X>>, <<Y1>>

pairs = df[[x_name, y_name]].dropna()
pearson  = stats.pearsonr(pairs[x_name], pairs[y_name])       # straight-line relationship
spearman = stats.spearmanr(pairs[x_name], pairs[y_name])      # any steady rise or fall
low, high = pearson.confidence_interval()

print(f"{len(pairs)} pairs")
print(f"Pearson r = {pearson.statistic:.4f} (95% CI {low:.4f} to {high:.4f}), "
      f"P = {pearson.pvalue:.4g}")
print(f"Spearman rho = {spearman.statistic:.4f}, P = {spearman.pvalue:.4g}")
'''),

("Relationship between X and Y", "Linear regression with graph", '''
# LINEAR REGRESSION: Y = slope * X + intercept, using every replicate
x_name  = <<X>>
y_names = <<YS>>              # one column, or all the replicates

# Stack the replicates: one row per reading, X repeated beside each Y
long = df[[x_name] + y_names].melt(id_vars=x_name, value_name="y").dropna()
x, y = long[x_name], long["y"]

r = stats.linregress(x, y)
print(f"Y = {r.slope:.6g} X + {r.intercept:.6g}")
print(f"R squared = {r.rvalue ** 2:.4f}, n = {len(x)}, P = {r.pvalue:.4g}")

fig.clear()
ax = fig.add_subplot(111)
ax.scatter(x, y, color="#1F4E9E", label="readings")
line = np.linspace(x.min(), x.max(), 100)
ax.plot(line, r.slope * line + r.intercept, color="black",
        label=f"R² = {r.rvalue ** 2:.4f}")
ax.set_xlabel(x_name)
ax.set_ylabel(y_names[0])
ax.legend(frameon=False)
show()                        # sends the graph to the Figure tab
'''),

# ----------------------------------------------------------------- assays
("Pharmacy assays", "TPC, TFC or TTC from a calibration curve", '''
# TOTAL PHENOLIC / FLAVONOID / TANNIN CONTENT FROM STANDARDS
conc_col    = <<X>>           # standard concentrations; empty on the extract's row
absorbance  = <<YS>>          # every replicate column
extract_mg_per_ml = 1.0       # concentration of your extract
dilution    = 1.0             # 10 if you diluted the extract 10 times
to_ug       = <<TO_UG>>             # 1 if the standards are in µg/mL, 1000 if in mg/mL
skip_zero   = False           # True leaves the zero standard out of the line

mean_abs  = df[absorbance].mean(axis=1)
standards = df[conc_col].notna() & mean_abs.notna()
if skip_zero:
    standards &= df[conc_col] != 0

r = stats.linregress(df.loc[standards, conc_col], mean_abs[standards])
print(f"Y = {r.slope:.6g} X + {r.intercept:.6g},  R squared = {r.rvalue ** 2:.4f}\\n")

# Rows with readings but no concentration are your samples
for row in df.index[df[conc_col].isna() & mean_abs.notna()]:
    readings = df.loc[row, absorbance].dropna()
    conc = (readings - r.intercept) / r.slope * to_ug * dilution     # µg/mL
    content = conc / extract_mg_per_ml              # µg/mg, the same as mg/g
    name = raw.loc[row].iloc[0] or f"row {row + 1}"
    print(f"{name}")
    print(f"   mean absorbance {readings.mean():.4f}, equivalent {conc.mean():.2f} µg/mL")
    print(f"   content = {content.mean():.2f} +/- {content.std():.2f} mg/g (SD, n = {len(content)})")
    if not mean_abs[standards].min() <= readings.mean() <= mean_abs[standards].max():
        print("   WARNING: outside the standards. Dilute the sample and read it again.")
'''),

("Pharmacy assays", "Percent inhibition from raw absorbance (DPPH)", '''
# PERCENT INHIBITION = (control - sample) / control x 100
samples = <<RAW_YS>>
control = <<CONTROL>>         # absorbance of the control; use your own reading!
blank   = 0.0                 # taken off both the control and the samples

percent = ((control - blank) - (df[samples] - blank)) / (control - blank) * 100
percent.columns = [f"{c} % inhibition" for c in samples]

table = percent.copy()
table["mean"], table["SD"] = percent.mean(axis=1), percent.std(axis=1)
table.insert(0, <<X>>, df[<<X>>])
print(table.round(2).to_string(index=False))

# Remove the # below to add the results to the sheet as new columns:
# for name in percent:
#     add_column(name, percent[name])
'''),

("Pharmacy assays", "Percent inhibition against a control group (animals)", '''
# PERCENT INHIBITION OF EACH TREATED GROUP, from counts or response times
control = <<A>>
treated = <<REST>>

ctrl_mean = df[control].mean()
print(f"Control mean = {ctrl_mean:.4g}\\n")
for name in treated:
    g = df[name].dropna()
    print(f"{name}: mean {g.mean():.4g} +/- {g.sem():.4g} (SEM, n = {len(g)}), "
          f"inhibition = {(ctrl_mean - g.mean()) / ctrl_mean * 100:.2f} %")
print("\\nFor P values use the Dunnett template on the original counts.")
'''),

("Pharmacy assays", "IC50 from a straight line on log concentration", '''
# IC50: fit % inhibition against log10(concentration), then solve for 50 %
conc_col   = <<X>>
inhibition = <<YS>>           # must be PERCENT INHIBITION, not absorbance
x_is_log   = <<IS_LOG>>            # True if the column already holds log values

long = df[[conc_col] + inhibition].melt(id_vars=conc_col, value_name="y").dropna()
if not x_is_log:
    long = long[long[conc_col] > 0]                 # zero has no logarithm
x = long[conc_col] if x_is_log else np.log10(long[conc_col])
y = long["y"]
if y.abs().max() < 5:
    print("WARNING: these look like absorbances. Calculate percent inhibition first.\\n")

r = stats.linregress(x, y)
ic50 = 10 ** ((50 - r.intercept) / r.slope)
print(f"Y = {r.slope:.4f} X + {r.intercept:.4f},  R squared = {r.rvalue ** 2:.4f}, n = {len(x)}")
print(f"IC50 = {ic50:.2f}  (same unit as {conc_col})")
if not y.min() <= 50 <= y.max():
    print("WARNING: 50 % is outside your data, so this IC50 is only a guess.")

fig.clear()
ax = fig.add_subplot(111)
ax.scatter(x, y, color="#D62728", marker="s", label="readings")
line = np.linspace(x.min(), x.max(), 100)
ax.plot(line, r.slope * line + r.intercept, color="black", label=f"IC50 = {ic50:.2f}")
ax.axhline(50, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel(f"log10 {conc_col}" if not x_is_log else conc_col)
ax.set_ylabel("% inhibition")
ax.legend(frameon=False)
show()
'''),

("Pharmacy assays", "IC50 from an S-shaped curve (4PL)", '''
# IC50 FROM A FOUR-PARAMETER CURVE: use it when the data level off at both ends
from scipy.optimize import curve_fit

conc_col = <<X>>
response = <<YS>>
x_is_log = <<IS_LOG>>

def four_pl(logx, bottom, top, log_ic50, hill):
    return bottom + (top - bottom) / (1 + 10 ** ((log_ic50 - logx) * hill))

long = df[[conc_col] + response].melt(id_vars=conc_col, value_name="y").dropna()
if not x_is_log:
    long = long[long[conc_col] > 0]
x = (long[conc_col] if x_is_log else np.log10(long[conc_col])).to_numpy()
y = long["y"].to_numpy()

rising = np.corrcoef(x, y)[0, 1] >= 0
start = [y.min(), y.max(), np.median(x), 1.0 if rising else -1.0]     # first guess
try:
    best, cov = curve_fit(four_pl, x, y, p0=start, maxfev=20000)
except RuntimeError:
    print("No S-shaped curve fits these data. Try the straight-line IC50 template.")
else:
    bottom, top, log_ic50, hill = best
    error = np.sqrt(np.diag(cov))[2] * stats.t.ppf(0.975, len(x) - 4)
    r2 = 1 - ((y - four_pl(x, *best)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"Bottom {bottom:.2f}, top {top:.2f}, Hill slope {hill:.2f}, R squared {r2:.4f}")
    print(f"IC50 = {10 ** log_ic50:.4g}  "
          f"(95% CI {10 ** (log_ic50 - error):.4g} to {10 ** (log_ic50 + error):.4g})")
    print("This is the midpoint between bottom and top. It is the dose giving 50 % "
          "inhibition only\\nif the curve runs from about 0 to 100 %.")

    fig.clear()
    ax = fig.add_subplot(111)
    ax.scatter(x, y, color="#1F4E9E")
    line = np.linspace(x.min(), x.max(), 200)
    ax.plot(line, four_pl(line, *best), color="black")
    ax.axvline(log_ic50, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel(f"log10 {conc_col}" if not x_is_log else conc_col)
    ax.set_ylabel("Response")
    show()
'''),

("Pharmacy assays", "qPCR fold change (2^-ddCt)", '''
# qPCR RELATIVE EXPRESSION: four columns of Ct values
<<CT_LINES>>

d_treated = (df[target_treated] - df[ref_treated]).dropna()     # delta Ct
d_control = (df[target_control] - df[ref_control]).dropna()
ddct = d_treated.mean() - d_control.mean()
r = stats.ttest_ind(d_treated, d_control)       # test the dCt values, not the folds

print(f"delta Ct treated {d_treated.mean():.3f}, control {d_control.mean():.3f}")
print(f"delta delta Ct = {ddct:.3f}")
print(f"Fold change = {2 ** -ddct:.4f},  P = {r.pvalue:.4g}")
print("Assumes both primer pairs amplify at about 100 % efficiency.")
'''),

# ----------------------------------------------------------------- graphs
("matplotlib", "Bar graph with error bars and points", '''
# BAR GRAPH: mean and error bar, with every reading shown
columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these
use_sd  = True                # False shows the SEM instead
y_label = "Value"

data   = df[columns]
errors = data.std() if use_sd else data.sem()

fig.clear()
ax = fig.add_subplot(111)
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
ax.bar(range(len(columns)), data.mean(), yerr=errors, capsize=5, edgecolor="black",
       color=[colors[i % len(colors)] for i in range(len(columns))])
for i, name in enumerate(columns):
    y = data[name].dropna()
    ax.scatter(np.linspace(i - 0.15, i + 0.15, len(y)), y, color="black", s=14, zorder=3)
import textwrap
names = [textwrap.fill(c, 14) for c in columns]        # wrap long names under the bars
ax.set_xticks(range(len(columns)), names, fontsize=8)
ax.set_ylabel(f"{y_label} (mean and {'SD' if use_sd else 'SEM'})")
ax.spines[["top", "right"]].set_visible(False)
show()

# fig.savefig(r"C:\\Users\\Public\\my_graph.png", dpi=600, bbox_inches="tight")    # save it from code
'''),

("matplotlib", "Bar graph with asterisks (each vs control)", '''
# BAR GRAPH WITH ASTERISKS: ANOVA, then Dunnett against the control
import textwrap

columns = selected if len(selected) > 1 else [<<A>>] + <<REST>>
control, treated = columns[0], columns[1:]      # the first one is the control

def stars(p):
    for cut, mark in ((0.0001, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p < cut:
            return mark
    return "ns"

groups = [df[c].dropna() for c in columns]
if len(groups) == 2:
    p_values = [stats.ttest_ind(*groups, equal_var=False).pvalue]     # Welch's t test
else:
    p_values = stats.dunnett(*groups[1:], control=groups[0], random_state=0).pvalue

mean = [g.mean() for g in groups]
sd   = [g.std() for g in groups]
fig.clear()
ax = fig.add_subplot(111)
ax.bar(range(len(columns)), mean, yerr=sd, capsize=5, color="#8FB8DE", edgecolor="black")
gap = 0.03 * max(m + s for m, s in zip(mean, sd))
for i, p in enumerate(p_values, start=1):
    ax.text(i, mean[i] + sd[i] + gap, stars(p), ha="center", fontsize=14)
    print(f"{columns[i]} vs {control}: P = {p:.4g}  {stars(p)}")
ax.set_ylim(top=1.15 * max(m + s for m, s in zip(mean, sd)))
ax.set_xticks(range(len(columns)), [textwrap.fill(c, 14) for c in columns], fontsize=8)
ax.set_ylabel("Mean and SD")
show()
'''),

("matplotlib", "Box plot", '''
# BOX PLOT: median, middle half of the data, and every reading
columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these
groups = [df[c].dropna() for c in columns]

fig.clear()
ax = fig.add_subplot(111)
ax.boxplot(groups, widths=0.5, showfliers=False)
for i, g in enumerate(groups, start=1):
    ax.scatter(np.linspace(i - 0.12, i + 0.12, len(g)), g, color="#0072B2", s=18, zorder=3)
ax.set_xticks(range(1, len(columns) + 1), columns, rotation=20, ha="right")
ax.set_ylabel("Value")
show()
'''),

("matplotlib", "Line graph with error bars", '''
# LINE GRAPH: mean of the replicates at each X, with the SD
two = len(selected) >= 2       # click the X header, then Ctrl+click the Y headers
x_name  = selected[0] if two else <<X>>
y_names = selected[1:] if two else <<YS>>

data = df[[x_name] + y_names].dropna(subset=[x_name]).sort_values(x_name)
mean, sd = data[y_names].mean(axis=1), data[y_names].std(axis=1)

fig.clear()
ax = fig.add_subplot(111)
ax.errorbar(data[x_name], mean, yerr=sd.fillna(0), marker="o", capsize=4, color="#0072B2")
ax.set_xlabel(x_name)
ax.set_ylabel("Mean and SD")
# ax.set_xscale("log")        # remove the # for a wide range of doses
show()
'''),

("plotly (interactive)", "Interactive box plot", '''
# INTERACTIVE GRAPH: opens in your browser; hover to read each value
import plotly.express as px

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these
long = df[columns].melt(var_name="group", value_name="value").dropna()
px.box(long, x="group", y="value", points="all").show()
'''),

("matplotlib", "Violin plot", '''
# VIOLIN PLOT: the shape of each group, best with 10 or more readings
columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these
groups = [df[c].dropna() for c in columns]

fig.clear()
ax = fig.add_subplot(111)
parts = ax.violinplot(groups, showmedians=True)
for body in parts["bodies"]:
    body.set_facecolor("#56B4E9"); body.set_edgecolor("black"); body.set_alpha(0.7)
ax.set_xticks(range(1, len(columns) + 1), columns, rotation=20, ha="right")
ax.set_ylabel("Value")
show()
'''),

("matplotlib", "Histogram with a normal curve", '''
# HISTOGRAM: how the readings are spread, with the matching normal curve
column = selected[0] if selected else <<A>>
x = df[column].dropna()

fig.clear()
ax = fig.add_subplot(111)
ax.hist(x, bins="auto", density=True, color="#8FB8DE", edgecolor="black")
line = np.linspace(x.min() - x.std(), x.max() + x.std(), 200)
ax.plot(line, stats.norm.pdf(line, x.mean(), x.std()), color="#D55E00")
ax.set_xlabel(column)
ax.set_ylabel("Density")
show()
'''),

("matplotlib", "Scatter with a fitted line and equation", '''
# SCATTER WITH A STRAIGHT LINE, one colour for each Y column
two = len(selected) >= 2       # click the X header, then Ctrl+click the Y headers
x_name  = selected[0] if two else <<X>>
y_names = selected[1:] if two else <<YS>>

fig.clear()
ax = fig.add_subplot(111)
for y_name in y_names:
    pairs = df[[x_name, y_name]].dropna()
    dots = ax.scatter(pairs[x_name], pairs[y_name], s=35, edgecolor="black")
    if pairs[x_name].nunique() < 3:
        continue                              # too few points for a line
    r = stats.linregress(pairs[x_name], pairs[y_name])
    line = np.linspace(pairs[x_name].min(), pairs[x_name].max(), 50)
    ax.plot(line, r.slope * line + r.intercept, color=dots.get_facecolor()[0],
            label=f"{y_name}\\nY = {r.slope:.4g}X + {r.intercept:.4g}, R² = {r.rvalue ** 2:.4f}")
ax.set_xlabel(x_name)
ax.legend(frameon=False, fontsize=7)
show()
'''),

("matplotlib", "Several small graphs side by side", '''
# ONE SMALL GRAPH PER COLUMN, all in one figure (for a results page)
import textwrap

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these

fig.clear()
# sharey=True gives them the same scale, so their heights can be compared
axes = np.atleast_1d(fig.subplots(1, len(columns), sharey=True))
for ax, name in zip(axes, columns):
    y = df[name].dropna()
    ax.bar(0, y.mean(), yerr=y.std(), capsize=5, color="#8FB8DE", edgecolor="black")
    ax.scatter(np.linspace(-0.2, 0.2, len(y)), y, color="black", s=12, zorder=3)
    ax.set_title(textwrap.fill(name, 14), fontsize=8)
    ax.set_xticks([])
    ax.spines[["top", "right"]].set_visible(False)
show()
'''),

("matplotlib", "Pie chart of the column totals", '''
# PIE CHART: only for parts of one whole
columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these

totals = df[columns].sum()
fig.clear()
ax = fig.add_subplot(111)
ax.pie(totals, labels=columns, autopct="%.1f%%", startangle=90,
       wedgeprops=dict(edgecolor="white"), textprops=dict(fontsize=8))
show()
'''),

# ---------------------------------------------------------------- seaborn
("seaborn", "Bar graph with dots", '''
# SEABORN BAR GRAPH: mean, SD and every reading in a few lines
import seaborn as sns

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these
show_dots = True                       # False removes the dots

long = df[columns].melt(var_name="group", value_name="value").dropna()
fig.clear()
ax = fig.add_subplot(111)
sns.barplot(long, x="group", y="value", hue="group", errorbar="sd", capsize=0.2,
            palette="colorblind", edgecolor="black", legend=False, ax=ax)
if show_dots:
    sns.stripplot(long, x="group", y="value", color="black", size=4, ax=ax)
ax.tick_params(axis="x", rotation=20, labelsize=8)
ax.set_xlabel("")
sns.despine(ax=ax)
show()
'''),

("seaborn", "Box plot with dots", '''
# SEABORN BOX PLOT
import seaborn as sns

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these

long = df[columns].melt(var_name="group", value_name="value").dropna()
fig.clear()
ax = fig.add_subplot(111)
sns.boxplot(long, x="group", y="value", hue="group", palette="Set2", legend=False,
            showfliers=False, ax=ax)
sns.stripplot(long, x="group", y="value", color="black", size=4, ax=ax)
ax.tick_params(axis="x", rotation=20, labelsize=8)
ax.set_xlabel("")
show()
'''),

("seaborn", "Violin with a box inside", '''
# SEABORN VIOLIN PLOT, with a small box plot inside each
import seaborn as sns

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these

long = df[columns].melt(var_name="group", value_name="value").dropna()
fig.clear()
ax = fig.add_subplot(111)
sns.violinplot(long, x="group", y="value", hue="group", palette="pastel", legend=False,
               inner="box", cut=0, ax=ax)
ax.tick_params(axis="x", rotation=20, labelsize=8)
ax.set_xlabel("")
show()
'''),

("seaborn", "Line with a confidence band", '''
# SEABORN LINE: mean of the replicates at each X, with a 95 % band
import seaborn as sns

two = len(selected) >= 2       # click the X header, then Ctrl+click the Y headers
x_name  = selected[0] if two else <<X>>
y_names = selected[1:] if two else <<YS>>

long = df[[x_name] + y_names].melt(id_vars=x_name, value_name="value").dropna()
fig.clear()
ax = fig.add_subplot(111)
sns.lineplot(long, x=x_name, y="value", marker="o", errorbar=("ci", 95), seed=0, ax=ax)
show()
'''),

("seaborn", "Regression line with a confidence band", '''
# SEABORN REGRESSION: points, straight line and 95 % band
import seaborn as sns

two = len(selected) >= 2       # click the X header, then Ctrl+click the Y headers
x_name  = selected[0] if two else <<X>>
y_names = selected[1:] if two else <<YS>>

long = df[[x_name] + y_names].melt(id_vars=x_name, value_name="value").dropna()
fig.clear()
ax = fig.add_subplot(111)
sns.regplot(long, x=x_name, y="value", color="#1F4E9E", seed=0, ax=ax)
show()
'''),

("seaborn", "Correlation heatmap", '''
# HEATMAP: how strongly every column goes with every other (Pearson r)
import seaborn as sns

columns = selected if len(selected) > 1 else list(df.dropna(axis=1, how="all").columns)

fig.clear()
ax = fig.add_subplot(111)
sns.heatmap(df[columns].corr(), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
            square=True, annot_kws=dict(size=8), cbar_kws=dict(shrink=0.5), ax=ax)
ax.tick_params(labelsize=7)
show()
'''),

# ----------------------------------------------------------------- plotly
("plotly (interactive)", "Bar graph with error bars", '''
# PLOTLY BAR GRAPH: opens in your browser; hover for the exact values
import plotly.graph_objects as go

columns = selected or <<GROUPS>>     # the headers you clicked, otherwise these

data = df[columns]
plot = go.Figure(go.Bar(x=columns, y=data.mean(),
                        error_y=dict(type="data", array=data.std())))
plot.update_layout(template="simple_white", yaxis_title="Mean and SD")
plot.show()

# plot.write_html(r"C:\\Users\\Public\\my_graph.html")      # a file you can send to a colleague
'''),

("plotly (interactive)", "Scatter or line", '''
# PLOTLY SCATTER: zoom with the mouse, click a legend entry to hide a series
import plotly.express as px

two = len(selected) >= 2       # click the X header, then Ctrl+click the Y headers
x_name  = selected[0] if two else <<X>>
y_names = selected[1:] if two else <<YS>>

long = df[[x_name] + y_names].melt(id_vars=x_name, var_name="series").dropna()
long = long.sort_values(x_name)
px.line(long, x=x_name, y="value", color="series", markers=True,
        template="simple_white").show()
'''),

# ------------------------------------------------------ sheet and files
("Sheet and files", "Add a calculated column to the sheet", '''
# ADD A COLUMN TO THE SHEET (Ctrl+Z on the sheet takes it back)
column = <<A>>

add_column(f"log10 {column}", np.log10(df[column].where(df[column] > 0)))
print("Added. Other ideas:")
print("  add_column('mean', df[['A', 'B', 'C']].mean(axis=1))")
print("  add_column('corrected', df['A'] - 0.045)")
'''),

("Sheet and files", "Put a results table on a new page", '''
# SEND A TABLE BACK TO THE APP AS A NEW PAGE
columns = <<GROUPS>>

table = df[columns].agg(["count", "mean", "std", "sem"]).T.round(4)
to_sheet(table, "Summary")            # a new page; Graph > Bar draws it with error bars
'''),

("Sheet and files", "Read an Excel, CSV or JSON file by its path", '''
# READ A FILE IN CODE. "Import data..." above does the same with a file window.
path = r"C:\\Users\\Public\\my_data.xlsx"             # keep the r before the quote

tables = read_file(path)              # {"Sheet1": table, ...}; works for Prism files too
for name, table in tables.items():
    print(f"--- {name}")
    print(table.head().to_string())
    # to_sheet(table, name)           # remove the # to open it as a page
'''),

("Sheet and files", "Save this sheet and the results to Excel", '''
# SAVE TO EXCEL: the data on one sheet, a summary on another
path = r"C:\\Users\\Public\\my_results.xlsx"

summary = df.agg(["count", "mean", "std", "sem"]).T
with pd.ExcelWriter(path) as book:
    raw.to_excel(book, sheet_name="Data", index=False)
    summary.to_excel(book, sheet_name="Summary")
print("Saved", path)
'''),

("Sheet and files", "Run the same analysis on every page", '''
# EVERY PAGE AT ONCE: pages is a dictionary of {page name: numbers on that page}
for name, data in pages.items():
    data = data.dropna(axis=1, how="all")           # leave out text-only columns
    print(f"--- {name}  ({data.shape[0]} rows)")
    if not data.empty:
        print(data.agg(["count", "mean", "std"]).T.round(3).to_string())
'''),
]


GRAPH_GROUPS = ("matplotlib", "seaborn", "plotly (interactive)")


def grouped() -> dict:
    """{menu group: [(title, code), ...]} in the order above."""
    out: dict = {}
    for group, title, code in TEMPLATES:
        out.setdefault(group, []).append((title, code))
    return out


def context(frame, x_col="", y_cols=(), selected=()) -> dict:
    """Decide which of the sheet's columns each placeholder should name.

    What the user chose comes first (selected headers, the X and Y boxes),
    then whatever the column names suggest.
    """
    numeric = [str(c) for c in frame.columns
               if sum(_to_float(v) is not None for v in frame[c]) >= 2]
    guess = C.guess_setup(frame)
    x = x_col or (guess.x_col if guess else "")
    if not x and not selected:
        x = next((c for c in numeric if C._CONC.search(c) and not _INHIB.search(c)
                  and re.search(r"\bconc|\bdose\b.*\(", c, re.I)), "")
    groups = list(selected) or [c for c in (y_cols or numeric) if c != x]
    groups = [c for c in groups if c in numeric] or numeric or ["Column A"]
    x = x or numeric[0] if numeric else x or "Column A"
    ys = list(y_cols) or [c for c in (selected or (guess.y_cols if guess else [])) if c != x] \
        or [c for c in numeric if c != x] or ["Column B"]
    inhib = [c for c in ys if _INHIB.search(c)] or \
            [c for c in numeric if _INHIB.search(c) and not re.match(r"(mean|sd)\b", c, re.I)]
    raw_ys = [c for c in ys if not _INHIB.search(c)] or \
             [c for c in numeric if c != x and not _INHIB.search(c)] or ys
    ct = [c for c in numeric if re.search(r"\b(ct|cq)\b", c, re.I)]
    ct = ct if len(ct) == 4 else (groups + ["Column B", "Column C", "Column D"])[:4]
    ct_names = ("target_treated", "ref_treated", "target_control", "ref_control")
    unit = guess.unit.lower().replace(" ", "") if guess else ""
    return {
        "GROUPS": groups, "A": groups[0], "B": (groups + ["Column B"])[1],
        "REST": groups[1:] or ["Column B"], "X": x, "Y1": ys[0], "YS": ys,
        "INHIB": inhib or ys, "RAW_YS": raw_ys, "IS_LOG": bool(re.search(r"\blog", x, re.I)),
        "TO_UG": 1000 if unit == "mg/ml" else 1, "CONTROL": 1.0,
        "CT_LINES": "\n".join(f"{n:<14} = {c!r}" for n, c in zip(ct_names, ct)),
    }


def fill(code: str, ctx: dict) -> str:
    """Put real column names into a template."""
    if "IC50" in code.split("\n", 2)[1]:
        ctx = {**ctx, "YS": ctx["INHIB"]}
    return re.sub(r"<<(\w+)>>", lambda m: ctx[m[1]] if m[1] == "CT_LINES"
                  else repr(ctx[m[1]]), code).lstrip("\n")

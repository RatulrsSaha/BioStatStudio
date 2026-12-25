# BioStat Studio

A free desktop app for statistics and graphs in pharmacy and biology labs, with
a built-in Python console.

## Install on Windows

**You cannot start the app by clicking `run.bat` here on GitHub.** Clicking a
file on a web page only shows you what is inside it. Download the project
first:

1. On the project's main page, click the green **Code** button, then
   **Download ZIP**.
2. Find the ZIP in your Downloads folder, **right-click it and choose
   "Extract All..."**. This step matters: Windows shows a ZIP as though it
   were a folder, but programs inside one cannot run.
3. Open the extracted folder and double-click **run.bat**.
4. If a blue box says *"Windows protected your PC"*, click **More info**, then
   **Run anyway**. Windows shows this for every file downloaded from the
   internet that it has not seen before.

The first run downloads the libraries it needs, about 600 MB, and takes 5 to
15 minutes. After that it starts in a few seconds. Everything is installed in
a `.venv` folder inside the app folder, so nothing else on the computer is
changed and deleting the folder removes it completely.

**Python 3.11 or newer must be installed.** If it is not, run.bat says so and
sends you to [python.org/downloads](https://www.python.org/downloads/). When
you install it, tick **"Add python.exe to PATH"** on the first screen.

### If nothing happens when you double-click run.bat

Open the folder, type `cmd` in the address bar and press Enter, then type
`run.bat` and press Enter. The window stays open and shows the reason.

| What you see | What it means |
|---|---|
| The window flashes and closes | You are running it from inside the ZIP. Extract it first. |
| "cannot find the rest of the app" | Only `run.bat` was saved. Download the whole ZIP. |
| "Python is not installed" | Install Python 3.11+ and tick "Add python.exe to PATH". |
| It opens the Microsoft Store | Use the installer from python.org, not the Store version. |
| "libraries could not be downloaded" | No internet, or a university or office proxy is blocking pip. |

## Install on macOS or Linux

```
pip install -r requirements.txt
python -m biostat
```

## Using it

1. Put each group or variable in its own column. Type into cells, paste from
   Excel with Ctrl+V, or **File > Open data file**, which reads CSV, TSV, TXT,
   Excel, JSON and Prism `.pzfx`. A file holding several tables or
   sheets asks which one you want.
2. Click a column header to select it; Ctrl+click adds more. **The order you
   click is the order used**, so pick X before Y.
3. Choose something from the **Analyze** or **Graph** menu.

**File > Load example data** sets up four treatment groups and a dose-response
curve so you can see it work straight away.

## The Figure tab

Every series gets its own colour button. The default palettes are colourblind
safe. *Blend first to last* fades the colours across a graded series, such as a
dose range. Export PNG at 300 or 600 dpi, or SVG and PDF for Illustrator and
Inkscape.

## The Python tab

A full script editor, not a prompt. Write as much code as you like and press
**F5** to run it, or Ctrl+Enter to run just the selection. Output appears
below, names you define survive between runs, and you can open and save `.py`
files.

Already in scope: `df` (the sheet as a DataFrame), `sheet` (the live grid),
`np`, `pd`, `stats` (scipy.stats), `plt`, `px` and `go` (plotly), `sns`
(seaborn), `pg` (pingouin), and `fig`, the figure behind the Figure tab.

```python
print(df.describe())
print(stats.ttest_ind(df["Control"].dropna(), df["High dose"].dropna()))

ax = fig.add_subplot(111)     # draw on the app's own figure
df.boxplot(ax=ax)
show()                        # send it to the Figure tab

px.box(df.melt(), x="variable", y="value").show()   # plotly, in your browser
```

## Where the numbers come from

Every test is computed by **scipy**, **statsmodels**, **pingouin** or
**scikit-posthocs**. Nothing statistical is hand-written here, and `tests/`
checks the reported values against those libraries directly.

```
python -m pytest tests -q
```

## Sharing it with people who have no Python

```
.\build_exe.ps1
```

produces `dist\BioStatStudio\`, a folder that runs on its own. It is around
300 MB, which is the price of bundling Python, Qt, matplotlib and scipy.

## What it does

Descriptives, Shapiro-Wilk normality, one-sample / unpaired / Welch / paired
t tests, Mann-Whitney, Wilcoxon signed-rank, one-way ANOVA with Tukey or
Dunnett, Kruskal-Wallis with Dunn, two-way ANOVA with interaction, Pearson and
Spearman correlation, linear regression, four-parameter dose-response with
IC50 and its confidence interval, and qPCR relative expression.

A **Prism classic** style preset gives bold axis titles, outward ticks, square
markers and SD error bars, and the Annotation box puts the fit equation inside
the plot the way Prism does.

Charts: vertical, horizontal, grouped and stacked bars; box; violin; column
scatter; histogram; pie; donut; line; stacked area; XY with a fitted line and
confidence band; and dose-response curves on a log axis.

Every series has its own colour and its own editable legend text. Palettes are
colourblind safe by default, with a gradient option and a first-to-last blend
for graded series such as a dose range. The legend can go in any corner or
outside the plot.

## Which test should I use?

Select your columns and press **Which test should I use?** above the Results
pane. It reports what it sees in the data, runs Shapiro-Wilk and Levene,
recommends a test and explains why, lists what to do next, and ends with the
design assumption that would make its advice wrong.

It recommends; it never runs the test for you. For two columns it first asks
whether they are independent groups or paired, because no software can tell
those apart and the answer changes the test.

## Preparing assay data

**Data > Average replicates** handles replicates side by side in columns,
stacked down the rows, or grouped by a label column, and can report mean, SD,
SEM, %CV and n.

**Data > Subtract blank** and **Data > Normalise to control** turn raw
absorbance into percent inhibition or percent of control. **Data > Transform**
does log10, ln, sqrt, square, reciprocal and x100.

Every one of these writes new columns. Your raw data is never overwritten.

## Standard curves and IC50

**Analyze > Standard curve: interpolate unknowns** fits a line to your
standards and reads concentrations back off it, with a confidence interval
from the inverse-prediction formula and a warning when a reading falls outside
the standards. Give it a dilution factor and a sample concentration and it
finishes the calculation, so the result comes out in the content units you
report rather than as a bare concentration.

**Analyze > IC50 from linear regression** fits percent inhibition against
log10 concentration and solves for 50%. The four-parameter logistic fit is
still there for data that plateau; the results say which was used.

## Importing Prism files

Both Prism formats are read directly. BioStat Studio is an independent project;
Prism is a trademark of its owner, who has no connection with this app.

`.pzfx` is XML; replicate subcolumns arrive as separate columns and points you
excluded in Prism come through as gaps rather than values.

`.prism` project files are zip archives whose data tables are plain CSV, so
those open too, with their sheet names and column headings intact. Analysis
sheets that Prism recomputes are marked "(results)" in the chooser.

Only the old binary `.pzf` resists. Open it in Prism and use **File > Save
As**, choosing **PZFX**.

## Calibration curves (0.4.0)

`Graph > Calibration curve with unknown` fits the standards, corrects the
sample for its blank, and reads the concentration off the line:

    A(corrected)  = A(sample) - A(blank)
    concentration = (A(corrected) - intercept) / slope      (unrounded)

If the standards were read without subtracting the reagent blank, that blank is
already inside the intercept. Subtracting it from the sample alone removes it
twice; tick "Subtract it from the standards too" instead.

## Pages, projects and zoom (0.5.0)

Each tab along the bottom is a page with its own sheet, results, graph and
Python script. `File > Save project` writes every page to one `.biostat` file
(plain JSON). In the Python tab, `pages["Page 2"]` is another page's sheet.
The code for one page is in `page.py`; the window that holds them is `app.py`.

## X and Y columns, percent inhibition (0.6.0)

The X axis and Y axis boxes above the sheet name the columns that XY graphs,
regression, correlation, IC50 and calibration use. Several Y columns are either
replicates (pooled for fitting, drawn as mean and error bar) or separate series.
`Data > Percent inhibition` turns raw readings into % inhibition columns; the
arithmetic is `transforms.percent_inhibition`.

## Python templates (0.7.0)

`templates.py` holds the scripts in the Python tab's Templates menu. Each entry
is (menu group, title, code); `<<GROUPS>>`, `<<X>>`, `<<YS>>` and similar become
the sheet's own column names. Add your own by copying an entry.

Names a script can use: `df`, `raw`, `X`, `Y`, `pages`, `fig`, `show()`,
`add_column(name, values)`, `to_sheet(table, name)`, `read_file(path)`, and
`np`, `pd`, `stats`, `pg`, `plt`, `px`.

## Asterisks (0.8.0)

`significance.py` picks the pairs and the test and draws the marks on bar, box,
violin and column scatter graphs. P values come from the same calls as the
Analyze menu.

## Graph tools (0.9.0)

Stars and brackets can be dragged; positions are kept in points, in
`FigureOptions.sig_moves`. The Python tab's Graphs menu (matplotlib, seaborn,
plotly) reads `selected`, the headers clicked in the sheet. `Results to sheet`
opens a script's table as a page; a mean column with an SD or SEM column beside
it is drawn as bars with error bars.

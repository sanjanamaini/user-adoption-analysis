# Flagged on day 28, the top 10% of students withdraw at 39.9% against 18.6% overall

Using only what a tutor could see in the first 28 days of an online module, a gradient-boosted model picks out a tenth of the class who go on to withdraw at 39.9%, 2.1 times the 18.6% base rate, a median of 61.5 days before they leave. It was trained on earlier terms and tested on a later one: 9,127 enrolments still registered on day 28. The first version of this project reported a ROC-AUC of 0.895. An audit found that most of it came from features that recorded the withdrawal instead of predicting it, and that its two headline findings were artefacts. The data is the Open University Learning Analytics Dataset; the work is in Python with scikit-learn, statsmodels and lifelines.

Project page: [sanjanamaini.github.io/withdrawal](https://sanjanamaini.github.io/withdrawal/?utm_source=github&utm_medium=readme&utm_campaign=withdrawal)

![Share of later withdrawals reached against share of students contacted on day 28, for the model, an inactivity rule and random choice](results/figures/day28_capacity.png)

If tutors can contact 10% of the later term on day 28 (left grey line), the model's list reaches 21.5% of everyone who will withdraw; ranking by days since the last click reaches 12.4%. Made by `notebooks/early_warning.py`.

## The question

A university that wants to keep students has a fixed number of tutors and has to decide whom to call while those students are still enrolled. Every week of waiting brings better data, marks above all, and fewer students left to help. So the question is not only who will withdraw, but on which day it can be known and how many can still be reached by then.

## The data

The [Open University Learning Analytics Dataset](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) (OULAD; Kuzilek, Hlosta and Zdrahal 2017, CC BY 4.0): 32,593 enrolments held by 28,785 students in 22 presentations of 7 modules, 2013 and 2014, with 10,655,280 rows of daily clicks. The unit is an enrolment, one student in one module presentation; the first version called these rows students. Six tables are committed in `data/`. The 454 MB click log is too large for GitHub, so `scripts/get_data.py` downloads it from the UCI repository and checks the archive against a pinned SHA-256. 102 enrolments are set aside because their timing cannot be known: 93 withdrawals with no date and 9 that unregistered but are recorded as a fail.

## How it works

The audit changes one thing at a time and keeps the first version's own model, a class-balanced Random Forest of 100 trees, so only the data change. It rebuilds the old feature table line for line, then fixes the grouping of assessment features, then the split, then the timing.

The rebuilt system asks a narrower question. On day k (0, 14, 28, 56 or 84) of a module, among enrolments still registered that day, who will withdraw? Features use only data dated before day k: clicks, engagement relative to classmates, deadlines due and met, marks and registration details (`src/oulad_ew.py`). Models train on the 2013B, 2013J and 2014B presentations and are tested on 2014J, the last one in the data, with settings fixed before the test set was scored. Four contenders run on each day: the module's historical rate, an inactivity rule, logistic regression and gradient-boosted trees, with 1,000 bootstrap resamples for the intervals.

Around that sit Kaplan-Meier curves and weekly withdrawal hazards by module, a check of error rates across groups of students, and a logistic regression in statsmodels that adjusts each module's withdrawal rate for who enrols in it.

## What the audit found

![ROC-AUC at each step of the audit: about 0.90 for the first version, 0.932 to 0.942 with its two bugs fixed, 0.662 and 0.669 on day-28 data](results/figures/leakage_ladder.png)

The first version computed its features over the whole course (assessments submitted, average submission day) and used them to predict withdrawal. A student who leaves in week 3 cannot submit in week 10, so the features are a clock that stops at withdrawal: the correlation between the day a student left and the number of assessments they submitted is 0.72. Restricted to what was observable on day 28, and tested on a later term, the same Random Forest scores 0.662. About 59% of the first version's lift above a coin toss was the model reading the future.

It had two more bugs. Assessment features were grouped by student rather than enrolment, so a student's marks in other modules leaked in, and a random row split put 1,121 students in both training and test. Fixing them raised the leaky score to 0.932, and to 0.942 on a later term. That rise is the tell: the problem was time, not identity.

![Weekly active students in the first 500,000 rows of the click log, which collapse after week 6, against all rows, which do not](results/figures/week7_check.png)

The first version's "week-7 cliff" was where the file was cut. It read only the first 500,000 rows of the click log, which is sorted by date within each presentation. Those rows stop on day 44 of module BBB 2013B, whose 1,526 students then vanish from the count. The old chart reproduces exactly, active students falling from 70.9% to 31.6% between weeks 6 and 7; on all rows they go from 87.4% to 85.9%.

Its claim that students who never submit withdraw at 79.5% was mostly reverse causation. 79.4% of the never-submitters who withdrew had already left before their first assessment was due. The forward-looking version holds up. Of 27,782 enrolments still registered at their first deadline, the 8,951 who missed it went on to withdraw at 31.8%, against 13.4% for those who submitted on time. That is 2.4 times as often, and a tutor can run that rule on the day of the deadline.

## What the rebuilt model found

| Day | Test enrolments | Eventual withdrawal rate | AUC, boosted trees (95% CI) | AUC, logistic | AUC, target "not passing" | Eventual withdrawals still enrolled |
|---|---|---|---|---|---|---|
| 0 | 10,147 | 27.8% | 0.697 (0.684-0.708) | 0.699 | 0.717 | 73.4% |
| 14 | 9,247 | 19.8% | 0.672 (0.659-0.687) | 0.671 | 0.727 | 55.7% |
| 28 | 9,127 | 18.6% | 0.669 (0.654-0.684) | 0.667 | 0.725 | 50.0% |
| 56 | 8,792 | 15.5% | 0.699 (0.684-0.713) | 0.691 | 0.784 | 39.8% |
| 84 | 8,484 | 12.4% | 0.699 (0.683-0.715) | 0.690 | 0.810 | 31.9% |

Earliness trades against accuracy. 26.6% of withdrawals happen before the module starts and half by day 27, so by day 84, when marks make the prediction sharpest, under a third of the students it exists to help are still enrolled.

The target matters more than the model. Students who fail behave much like students who withdraw, and the first version counted failing as staying. Asking "who will not pass?" with the same features lifts the AUC on every day. A support team would want to reach both groups, so that is the better target for a real system.

Logistic regression matches the boosted trees: the bootstrap interval for the difference covers zero on four of the five days. The transparent model is the better tool. The module's historical rate and the inactivity rule sit near 0.6.

On day 28 the flagged tenth is 39.9% eventual leavers. At 20% capacity the list reaches 35.7% of them, against 26.4% for the inactivity rule. Predicted risk stays within 6.8 points of the observed rate across the ten risk deciles, so a predicted 40% means roughly 40%. The first marks carry most of the signal, followed by missed deadlines.

The list follows real differences in risk between groups. The most deprived fifth is flagged at 12.3% against 7.1% for the least deprived, and disabled students at 18.4% against 9.1%, in line with their higher withdrawal rates. Calibration stays within 3 points in every group, although disabled students' risk is under-predicted by 2.7 points, the direction that harms them. The model separates leavers less well for women (AUC 0.634) than for men (0.697), and a deployment should report that gap.

Module CCC loses 44.2% of its students, and adjusting for who enrols barely changes it (44.3%), so its course design deserves a look. GGG's low rate is partly its intake: 11.4% raw, 18.4% once its students are made comparable.

## What it does not show

An AUC of 0.669 ranks students; it does not predict individuals. Six in ten flagged students would not have left, so any outreach has to be supportive, never punitive.

This is one university, 2013 and 2014, with one test term. Reasons for leaving are not recorded.

OULAD does not say when marks were returned, so a score is treated as known on the day it was submitted.

Nothing here measures whether an intervention works, only whom it should reach first.

## Run it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/get_data.py     # downloads the 454 MB click log from UCI, checks the committed tables
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace early_warning.ipynb
```

The notebook writes `results/metrics.json`, the CSV tables and the figures. The first run also caches the daily clicks as `data/daily_clicks.parquet` (not committed). Requirements are pinned and tested with Python 3.9.

## What is in here

```
scripts/get_data.py             downloads studentVle.csv from UCI and checks the committed tables
data/                           six OULAD tables (the click log is downloaded, not committed)
src/oulad_ew.py                 at-risk sets and features observable before day k
notebooks/early_warning.py      the analysis (paired with early_warning.ipynb, executed)
results/metrics.json            every number quoted above
results/*.csv                   results by day, target, group and module, and the audit ladder
results/figures/                every chart, including survival curves and module hazards
main.ipynb, charts/             the first version, kept unchanged (with its output data/cleaned.csv)
```

Data credit: Open University Learning Analytics Dataset, Kuzilek, Hlosta and Zdrahal (2017), CC BY 4.0.

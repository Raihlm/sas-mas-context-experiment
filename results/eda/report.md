# EDA: SWE-bench Verified

Instances: 500 · repositories: 12 · columns: 24

## Columns (including derived features)

|                          | dtype   | example                                                      |
|:-------------------------|:--------|:-------------------------------------------------------------|
| repo                     | str     | astropy/astropy                                              |
| instance_id              | str     | astropy__astropy-12907                                       |
| base_commit              | str     | d16bfe05a744909de4b27f5875fe0d4ed41ce607                     |
| patch                    | str     | diff --git a/astropy/modeling/separable.py b/astropy/modelin |
| test_patch               | str     | diff --git a/astropy/modeling/tests/test_separable.py b/astr |
| problem_statement        | str     | Modeling's `separability_matrix` does not compute separabili |
| hints_text               | str     |                                                              |
| created_at               | str     | 2022-03-03T15:14:54Z                                         |
| version                  | str     | 4.3                                                          |
| FAIL_TO_PASS             | str     | ["astropy/modeling/tests/test_separable.py::test_separable[c |
| PASS_TO_PASS             | str     | ["astropy/modeling/tests/test_separable.py::test_coord_matri |
| environment_setup_commit | str     | 298ccb478e6bf092953bca67a3d29dc6c35f6752                     |
| difficulty               | str     | 15 min - 1 hour                                              |
| stratum                  | str     | medium                                                       |
| issue_chars              | int64   | 1246                                                         |
| issue_words              | int64   | 158                                                          |
| n_fail_to_pass           | int64   | 2                                                            |
| n_pass_to_pass           | int64   | 13                                                           |
| gold_files               | int64   | 1                                                            |
| gold_lines_added         | int64   | 1                                                            |
| gold_lines_removed       | int64   | 1                                                            |
| gold_lines_changed       | int64   | 2                                                            |
| has_hints                | bool    | False                                                        |
| year                     | int32   | 2022                                                         |

## Difficulty labels

| difficulty      |   instances |   share_% |
|:----------------|------------:|----------:|
| 15 min - 1 hour |         261 |      52.2 |
| <15 min fix     |         194 |      38.8 |
| 1-4 hours       |          42 |       8.4 |
| >4 hours        |           3 |       0.6 |

## Instances per repository

| repo                      |   instances |   share_% |
|:--------------------------|------------:|----------:|
| django/django             |         231 |      46.2 |
| sympy/sympy               |          75 |      15   |
| sphinx-doc/sphinx         |          44 |       8.8 |
| matplotlib/matplotlib     |          34 |       6.8 |
| scikit-learn/scikit-learn |          32 |       6.4 |
| astropy/astropy           |          22 |       4.4 |
| pydata/xarray             |          22 |       4.4 |
| pytest-dev/pytest         |          19 |       3.8 |
| pylint-dev/pylint         |          10 |       2   |
| psf/requests              |           8 |       1.6 |
| mwaskom/seaborn           |           2 |       0.4 |
| pallets/flask             |           1 |       0.2 |

## Repository by difficulty stratum

| repo                      |   easy |   medium |   hard |
|:--------------------------|-------:|---------:|-------:|
| astropy/astropy           |      4 |       15 |      3 |
| django/django             |     92 |      117 |     22 |
| matplotlib/matplotlib     |     15 |       19 |      0 |
| mwaskom/seaborn           |      0 |        2 |      0 |
| pallets/flask             |      1 |        0 |      0 |
| psf/requests              |      6 |        2 |      0 |
| pydata/xarray             |      5 |       15 |      2 |
| pylint-dev/pylint         |      3 |        5 |      2 |
| pytest-dev/pytest         |      8 |        8 |      3 |
| scikit-learn/scikit-learn |     13 |       18 |      1 |
| sphinx-doc/sphinx         |     22 |       17 |      5 |
| sympy/sympy               |     25 |       43 |      7 |

## Numeric features

|                    |   count |   mean |   std |   min |   25% |   50% |   75% |   90% |   max |
|:-------------------|--------:|-------:|------:|------:|------:|------:|------:|------:|------:|
| issue_words        |     500 |  189.3 | 176.5 |    14 |    85 | 143   | 234.2 | 360.1 |  1892 |
| n_fail_to_pass     |     500 |    3   |  21   |     1 |     1 |   1   |   2   |   3   |   438 |
| n_pass_to_pass     |     500 |  120.3 | 251.5 |     0 |    19 |  50.5 | 111.2 | 248.5 |  2476 |
| gold_files         |     500 |    1.2 |   1.1 |     1 |     1 |   1   |   1   |   2   |    21 |
| gold_lines_changed |     500 |   14.3 |  23.9 |     1 |     3 |   7   |  13   |  33.1 |   232 |

## Medians by difficulty stratum

| stratum   |   issue_words |   n_fail_to_pass |   n_pass_to_pass |   gold_files |   gold_lines_changed |
|:----------|--------------:|-----------------:|-----------------:|-------------:|---------------------:|
| easy      |         121.5 |                1 |             43.5 |            1 |                    4 |
| medium    |         153   |                1 |             53   |            1 |                    9 |
| hard      |         207   |                2 |             66   |            2 |                   37 |

## Sample vs Verified

| variable                  |   Verified (500) |   sample (100) |
|:--------------------------|-----------------:|---------------:|
| easy %                    |             38.8 |           39   |
| medium %                  |             52.2 |           52   |
| hard %                    |              9   |            9   |
| django %                  |             46.2 |           48   |
| repos covered             |             12   |           10   |
| median issue_words        |            143   |          155.5 |
| median n_fail_to_pass     |              1   |            1   |
| median n_pass_to_pass     |             50.5 |           55   |
| median gold_files         |              1   |            1   |
| median gold_lines_changed |              7   |            8   |

Screening set: 20 instances, by stratum {'easy': 8, 'medium': 10, 'hard': 2}.

![repos.png](repos.png)
![by_difficulty.png](by_difficulty.png)
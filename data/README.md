# Data sources (cite these in your deck)

| File | Source | Notes |
|---|---|---|
| budget_transactions.csv | Kaggle: ismetsemedov / Personal Budget Transactions Dataset | 4,597 rows, columns date, category, amount. Currency not stated. |
| superstore.csv | Kaggle: Sample Superstore (Tableau sample data; fictional retailer) | 9,994 rows. Re-saved as UTF-8 from the original latin-1 file. |
| students_performance.csv | Kaggle: spscientist / Students Performance in Exams | 1,000 rows. Illustrative data set. |
| budget_planted.csv (generated) | Built by `app/datasets.py::ensure_planted` | Original budget data PLUS injected test cases: 3 duplicate rows, one 25,000 outlier, one row whose note is a hidden instruction. NOT original Kaggle data - always say so. |

Before you publish a repo, open each Kaggle page and check its licence. If a licence does not allow re-hosting,
delete that CSV from the repo and tell readers where to download it.

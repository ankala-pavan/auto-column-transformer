# Auto Column Transformer

**Mini-pipeline**
a reusable **`ColumnTransformer`** that handles every common column type
in one `fit`/`transform` call — **numeric, categorical, long text, and datetime**.

I built this because most real jobs have messy, mixed-dtype DataFrames, and
wiring up preprocessing by hand every time is slow and error-prone.
This one auto-detects column types and builds the right pipeline for each.

---

## What it does

Given **any** DataFrame, it:

1. **Detects column types** automatically
   - numeric, categorical, long text, datetime
   - separates *long text* from *categorical* using content heuristics
2. **Builds a per-type mini-pipeline**:

| Column type | Steps |
|---|---|
| **numeric**     | `SimpleImputer(mean)` → `StandardScaler` |
| **categorical** | `SimpleImputer(mode)` → `OneHotEncoder(handle_unknown='ignore')` |
| **text**        | `SimpleImputer("")` → `TfidfVectorizer` |
| **datetime**    | year / month / day / dayofweek / quarter |

3. Returns **one object** you can `fit_transform` on train and `transform` on test —
   **no data leakage, no manual column lists, no crashes on unseen categories.**

---

## Why I built it

At work I kept repeating the same preprocessing steps for every new dataset:
split numeric vs categorical, impute, scale, one-hot, TF-IDF, extract dates…
and kept making the same mistakes (leakage, all-NaN columns breaking imputers,
unseen categories at test time).

This repo turns that into **one function call**:

```python
preprocessor, types = build_pipeline(df)
X = preprocessor.fit_transform(df)
```
## Project structure

```
auto-column-transformer/
├── README.md
├── requirements.txt
├── demo.py
├── notebooks/
│   └── walkthrough.ipynb
├── pipeline/
│   ├── __init__.py
│   ├── column_typer.py
│   └── build_pipeline.py
└── tests/
    └── test_pipeline.py

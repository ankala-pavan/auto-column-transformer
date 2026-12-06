
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline.build_pipeline import build_pipeline


# ---- synthetic data covering every column type ----
np.random.seed(0)
n = 200
df = pd.DataFrame({
    'age':      np.random.normal(35, 10, n).round(1),
    'salary':   np.random.normal(60000, 15000, n).round(0),
    'city':     np.random.choice(['Mumbai', 'Delhi', 'Pune'], n),
    'gender':   np.random.choice(['M', 'F'], n),
    'status':   np.random.choice(['active', 'inactive'], n),
    'product_code': [f'SKU-{i:08d}' for i in range(n)],
    'review':   np.random.choice([
        'Great product, works perfectly and arrived fast',
        'Terrible quality, broke after two days of use',
        'Good value for money, would buy again',
        'Not what I expected, the color was wrong',
    ], n),
    'signup_date': pd.date_range('2022-01-01', periods=n, freq='D'),
})

# inject NaNs to prove the imputers work
df.loc[::10, 'age'] = np.nan
df.loc[::15, 'city'] = np.nan

print("=== Raw data (first 5 rows) ===")
print(df.head(), '\n')

print("=== Missing values per column ===")
print(df.isna().sum(), '\n')

# ---- split so we can show train/test behaviour (no leakage) ----
X_train, X_test = train_test_split(df, test_size=0.2, random_state=42)

# ---- build preprocessor from TRAIN only ----
preprocessor, types = build_pipeline(X_train, max_tfidf_features=50)

print("=== Detected column types ===")
for k, v in types.items():
    print(f"{k:12s}: {v}")
print()

# ---- fit on train, transform both ----
X_train_t = preprocessor.fit_transform(X_train)
X_test_t  = preprocessor.transform(X_test)     # transform only — no refit

print("=== Shapes ===")
print("X_train raw       :", X_train.shape)
print("X_train transformed:", X_train_t.shape)
print("X_test  transformed:", X_test_t.shape)
print()

# ---- feature names: exactly what the model WOULD see ----
feat_names = preprocessor.get_feature_names_out()
print(f"=== {len(feat_names)} output features ===")
print(list(feat_names), '\n')

# ---- peek at the actual matrix ----
print("=== First 3 rows of transformed train matrix ===")
print(pd.DataFrame(X_train_t, columns=feat_names).head(3).to_string())

# ---- sanity: no NaNs survive, everything is numeric ----
print("\n=== Sanity checks ===")
print("Any NaN left?      ", np.isnan(X_train_t).any())
print("All numeric dtype? ", np.issubdtype(X_train_t.dtype, np.number))
print("Train/test columns match?", X_train_t.shape[1] == X_test_t.shape[1])
"""Assemble a ColumnTransformer that handles every column type."""
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from .column_typer import detect_column_types


def build_pipeline(df, max_tfidf_features=100):
    """Build a ColumnTransformer based on column types detected in `df`."""
    types = detect_column_types(df)

    # 1) NUMERIC: impute mean -> standardize
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler',  StandardScaler()),
    ])

    # 2) CATEGORICAL: impute mode -> one-hot encode
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot',  OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    # 3) TEXT: impute constant -> TF-IDF
    text_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='')),
        ('tfidf',   TfidfVectorizer(max_features=max_tfidf_features,
                                    ngram_range=(1, 2),
                                    stop_words='english')),
    ])

    # 4) DATETIME: extract calendar features
    datetime_pipe = Pipeline([
        ('extract', _DatetimeExtractor()),
    ])

    return ColumnTransformer(
        transformers=[
            ('num',  numeric_pipe,     types['numeric']),
            ('cat',  categorical_pipe, types['categorical']),
            ('txt',  text_pipe,        types['text']),
            ('dt',   datetime_pipe,    types['datetime']),
        ],
        remainder='drop',          # drop anything not handled
        verbose_feature_names_out=False,
    ), types
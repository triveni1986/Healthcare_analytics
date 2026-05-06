"""
Train a baseline model on `data/processed.csv`.
Usage:
  python models/train.py --data data/processed.csv --model models/model.pkl

The script will:
- Load CSV, assume last column is the target unless `--target` provided.
- Infer task type (classification vs regression) heuristically.
- Train a RandomForest (Classifier or Regressor) with a simple preprocessing pipeline.
- Save the fitted pipeline to `--model` and print/save metrics.
"""
import argparse
import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


def infer_task(y: pd.Series):
    # If numeric and many unique values -> regression
    if pd.api.types.is_numeric_dtype(y):
        if y.nunique() > 20:
            return 'regression'
        else:
            return 'classification'
    else:
        return 'classification'


def build_pipeline(X: pd.DataFrame):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipe, numeric_cols),
        ('cat', cat_pipe, categorical_cols)
    ])
    return preprocessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Processed CSV with features + target')
    parser.add_argument('--model', required=True, help='Output path to save trained model pipeline (joblib)')
    parser.add_argument('--target', required=False, help='Target column name; if omitted uses last column')
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if df.empty:
        raise SystemExit('Input CSV appears empty')

    target_col = args.target if args.target else df.columns[-1]
    if target_col not in df.columns:
        raise SystemExit(f'Target column `{target_col}` not found in data')

    X = df.drop(columns=[target_col])
    y = df[target_col]

    task = infer_task(y)
    print('Inferred task:', task)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.random_state)

    preprocessor = build_pipeline(X)

    if task == 'classification':
        model = RandomForestClassifier(n_estimators=100, random_state=args.random_state)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=args.random_state)

    pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    metrics = {}
    if task == 'classification':
        try:
            metrics['accuracy'] = accuracy_score(y_test, preds)
            metrics['f1_macro'] = f1_score(y_test, preds, average='macro')
        except Exception as e:
            metrics['error'] = str(e)
    else:
        metrics['rmse'] = float(mean_squared_error(y_test, preds, squared=False))
        metrics['r2'] = float(r2_score(y_test, preds))

    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    joblib.dump({'pipeline': pipeline, 'task': task, 'target': target_col, 'metrics': metrics}, args.model)

    metrics_path = os.path.splitext(args.model)[0] + '_metrics.json'
    with open(metrics_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)

    print('Training complete. Saved model to', args.model)
    print('Metrics:', json.dumps(metrics))


if __name__ == '__main__':
    main()

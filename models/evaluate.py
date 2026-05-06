"""
Evaluate a saved model pipeline against a CSV dataset.
Usage:
  python models/evaluate.py --data data/processed.csv --model models/model.pkl

This will load the saved pipeline (joblib) and evaluate on a held-out test split
(using the same random state default 42) and save simple plots to `figures/`.
"""
import argparse
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, mean_squared_error, r2_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    model_obj = joblib.load(args.model)
    pipeline = model_obj.get('pipeline') if isinstance(model_obj, dict) else model_obj
    task = model_obj.get('task', 'classification') if isinstance(model_obj, dict) else 'classification'
    target = model_obj.get('target') if isinstance(model_obj, dict) else None

    target_col = target if target in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.random_state)
    preds = pipeline.predict(X_test)

    os.makedirs('figures', exist_ok=True)

    if task == 'classification':
        cm = confusion_matrix(y_test, preds, labels=np.unique(y_test))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_test))
        fig, ax = plt.subplots(figsize=(6,6))
        disp.plot(ax=ax)
        fig.savefig('figures/confusion_matrix.png')
        print('Saved confusion matrix to figures/confusion_matrix.png')
    else:
        rmse = mean_squared_error(y_test, preds, squared=False)
        r2 = r2_score(y_test, preds)
        print(f'RMSE: {rmse:.4f}, R2: {r2:.4f}')
        plt.figure()
        plt.scatter(y_test, preds, alpha=0.6)
        plt.xlabel('True')
        plt.ylabel('Predicted')
        plt.title('True vs Predicted')
        plt.tight_layout()
        plt.savefig('figures/true_vs_pred.png')
        print('Saved scatter to figures/true_vs_pred.png')


if __name__ == '__main__':
    main()

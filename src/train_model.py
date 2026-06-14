import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
import joblib
from pathlib import Path

from preprocessing import build_label_mappings, engineer_features, FEATURE_COLUMNS

DATA_PATH = Path(__file__).parent.parent / 'data' / 'ecommerce_behavior.csv'
MODELS_DIR = Path(__file__).parent.parent / 'models'


def train():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} events")

    session_labels = df.groupby('user_session')['event_type'].apply(
        lambda x: int('purchase' in x.values)
    )
    df['is_purchase'] = df['user_session'].map(session_labels)

    df_train = df[df['event_type'] != 'purchase'].copy()
    print(f"Training on {len(df_train):,} non-purchase events")
    print(f"Positive rate: {df_train['is_purchase'].mean():.2%}")

    mappings = build_label_mappings(df_train)
    X = engineer_features(df_train, mappings)
    y = df_train['is_purchase'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        random_state=42,
        eval_metric='auc',
        early_stopping_rounds=20,
        verbosity=1
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=20)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    print(f"\n{'='*40}")
    print(f"AUC-ROC:   {auc:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Confusion Matrix:\n{np.array(cm)}")
    print(f"{'='*40}\n")

    importance = dict(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODELS_DIR / 'model.pkl')
    joblib.dump(mappings, MODELS_DIR / 'preprocessor.pkl')

    metrics = {
        'auc_roc': round(auc, 4),
        'f1_score': round(f1, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'confusion_matrix': cm,
        'roc_curve': {'fpr': fpr[::10].tolist(), 'tpr': tpr[::10].tolist()},
        'feature_importance': importance,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'positive_rate': round(float(y_train.mean()), 4)
    }
    with open(MODELS_DIR / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved to {MODELS_DIR / 'model.pkl'}")
    print(f"Preprocessor saved to {MODELS_DIR / 'preprocessor.pkl'}")
    print(f"Metrics saved to {MODELS_DIR / 'metrics.json'}")


if __name__ == '__main__':
    train()

"""은행 고객 이탈 예측 모델 학습.

사용법:
    python train.py --data data/churn.csv --out artifacts/
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 2025
DROP_COLS = ["RowNumber", "CustomerId", "Surname"]
TARGET = "Exited"
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
CATEGORICAL = ["Geography", "Gender", "HasCrCard", "IsActiveMember"]


def build_pipeline() -> ImbPipeline:
    """전처리 → SMOTE → RandomForest 를 하나로 묶는다.

    SMOTE 를 파이프라인 안에 두는 이유: 학습 fold 안에서만 오버샘플링해야
    검증 데이터에 합성 샘플이 새지 않는다.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=SEED)),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ]
    )


def plot_feature_importance(pipeline: ImbPipeline, out_path: Path) -> None:
    ohe = pipeline.named_steps["preprocessor"].transformers_[1][1]
    columns = NUMERIC + list(ohe.get_feature_names_out(CATEGORICAL))
    importance = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_, index=columns
    ).sort_values(ascending=False)

    top = importance.head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top.values, y=top.index, hue=top.index, palette="viridis", legend=False)
    plt.title("Top 10 feature importances (bank churn)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/churn.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-size", type=float, default=0.3)
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"데이터 파일이 없습니다: {args.data}")
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data).drop(columns=DROP_COLS)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=SEED, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    plot_feature_importance(pipeline, args.out / "feature_importance.png")
    joblib.dump(pipeline, args.out / "model.joblib")
    print(f"저장됨: {args.out / 'model.joblib'}")


if __name__ == "__main__":
    main()

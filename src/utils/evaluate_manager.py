import sys
from pathlib import Path

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from dataclasses import dataclass, field

import pandas as pd
from catboost import CatBoostClassifier
from pandas.api.types import is_categorical_dtype, is_string_dtype
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

CATBOOST_PARAMS = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3,
    "random_seed": 42,
    "verbose": 0,
    "thread_count": 1,
    "eval_metric": "AUC",
    "auto_class_weights": "Balanced",
    "verbose": 100,
}

@dataclass
class ScoringResult:
    roc_auc: float = 0.0
    gini: float = 0.0
    primary_score: float = 0.0
    details: dict = field(default_factory=dict)

    def __str__(self):
        return f"ROC-AUC: {self.roc_auc}\nGini: {self.gini}\n Feature details: {self.details}"


class EvaluateManager:
    def __init__(self, scoring_metric: str = "roc_auc", target_column: str = "target", id_column: str = "id"):
        self.catboost_params = CATBOOST_PARAMS
        
        self.metric = scoring_metric
        self.target_column = target_column
        self.id_column = id_column
        
    def evaluate(self, train: pd.DataFrame, val_df: pd.DataFrame) -> ScoringResult:
        """
        Оценивает производительность модели CatBoostClassifier на предоставленных тренировочных и валидационных данных.

        Аргументы:
            train (pd.DataFrame): Датафрейм с обучающими данными. Должен содержать id_column и target_column.
            val_df (pd.DataFrame): Датафрейм с валидационными данными. Должен содержать id_column и target_column.

        Возвращает:
            float: Значение метрики (ROC-AUC или Gini), вычисленное на валидационном наборе.
        """

        train_df = train.copy()
        val_df = val_df.copy()

        feature_cols = [
            c for c in train_df.columns if c not in (self.id_column, self.target_column)
        ]

        X_train = train_df[feature_cols].copy()
        y_train = train_df[self.target_column].copy()
        X_test = val_df[feature_cols].copy()

        X_train = X_train.fillna(-999)
        X_test = X_test.fillna(-999)

        # Same idea as scoring.py (object → cat); also string/category dtypes so UUIDs
        # are not fed to CatBoost as numeric (avoids "Cannot convert ... to float").
        cat_features = []
        for i, col in enumerate(X_train.columns):
            s = X_train[col]
            if s.dtype == "object" or is_string_dtype(s) or is_categorical_dtype(s):
                X_train[col] = X_train[col].astype(str)
                X_test[col] = X_test[col].astype(str)
                cat_features.append(i)

        print('CatBoost learning...')
        model = CatBoostClassifier(**CATBOOST_PARAMS)
        model.fit(X_train, y_train, cat_features=cat_features or None)

        # print('Cross-validation...')
        # _cat = cat_features or None
        # try:
        #     cv_scores = cross_val_score(
        #         CatBoostClassifier(**CATBOOST_PARAMS),
        #         X_train,
        #         y_train,
        #         cv=5,
        #         scoring="roc_auc",
        #         params={"cat_features": _cat},
        #     )
        #     cv_mean = float(cv_scores.mean())
        #     cv_std = float(cv_scores.std())
        # except Exception:
        #     cv_mean = float("nan")
        #     cv_std = float("nan")

        print('Testing...')
        test_probas = model.predict_proba(X_test)[:, 1]

        roc_auc = roc_auc_score(val_df[self.target_column], test_probas)
        gini = 2 * roc_auc - 1

        feature_importance = dict(
            zip(feature_cols, model.get_feature_importance().tolist(), strict=False)
        )
        top_features = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )

        primary_score = roc_auc if self.metric == "roc_auc" else gini

        result = ScoringResult(
            roc_auc=round(roc_auc, 6),
            gini=round(gini, 6),
            primary_score=round(primary_score, 6),
            details={
                # "cv_mean_auc": round(cv_mean, 6) if cv_mean == cv_mean else 0.0,
                # "cv_std_auc": round(cv_std, 6) if cv_std == cv_std else 0.0,
                "n_features": len(feature_cols),
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "top_features": top_features,
            },
        )

        return result


if __name__ == "__main__":
    df = pd.read_csv('../../output/train.csv')    

    train = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train.index)

    evaluate_manager = EvaluateManager(target_column='target')
    result = evaluate_manager.evaluate(train, val_df)
    print(result)

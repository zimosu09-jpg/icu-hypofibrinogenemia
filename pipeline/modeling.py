"""Fixed ensemble registry and canonical configuration labels."""
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from xgboost import XGBClassifier


def get_models_and_grid(neg_pos_ratio):
    models_and_grid = {
        "Logistic Regression": {
            "estimator": LogisticRegression(
                max_iter=2000,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0]
            }
        },

        # Lasso（L1 logistic）
        "Lasso": {
            "estimator": LogisticRegression(
                penalty='l1',
                solver='liblinear',
                max_iter=2000,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0]
            }
        },

        # Ridge（L2 logistic）
        "Ridge": {
            "estimator": LogisticRegression(
                penalty='l2',
                solver='lbfgs',
                max_iter=2000,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0]
            }
        },

        # Elastic Net（Enet）
        "Enet": {
            "estimator": LogisticRegression(
                penalty='elasticnet',
                solver='saga',
                l1_ratio=0.5,
                max_iter=2000,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "l1_ratio": [0.2, 0.5, 0.8]
            }
        },

        # SVM
        "SVM": {
            "estimator": SVC(
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=42
            ),
            "param_grid": {
                "C": [0.1, 1.0, 10.0],
                "gamma": ['scale', 'auto']
            }
        },

        "Stepglm": {
            "estimator": LogisticRegression(
                penalty='l1',
                solver='liblinear',
                max_iter=2000,
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "C": [0.01, 0.1, 1.0, 10.0]
            }
        },

        # LDA
        "LDA": {
            "estimator": LinearDiscriminantAnalysis(),
            "param_grid": {}
        },

        # NaiveBayes
        "NaiveBayes": {
            "estimator": GaussianNB(),
            "param_grid": {}
        },
        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=50,
                class_weight='balanced',
                random_state=42
            ),
            "param_grid": {
                "max_depth": [4, 6, 8, None],
                "min_samples_leaf": [20, 50, 100]
            }
        },

        # ==========
        # Random Forest / RF
        # ==========
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=30,
                max_features='sqrt',
                class_weight='balanced',
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "n_estimators": [200, 300, 500],
                "max_depth": [6, 8, 10],
                "min_samples_leaf": [10, 30, 50],
                "max_features": ['sqrt', 'log2']
            }
        },

        # ==========
        # GBM（GradientBoosting）
        # ==========
        "GBM": {
            "estimator": GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=42
            ),
            "param_grid": {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3, 4],
                "subsample": [0.8, 1.0]
            }
        },

        # ==========
        # ==========
        "glmBoost": {
            "estimator": GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=1,
                subsample=0.8,
                random_state=42
            ),
            "param_grid": {
                "n_estimators": [200, 300, 500],
                "learning_rate": [0.03, 0.05, 0.1]
            }
        },

        # ==========
        # CatBoost
        # ==========
        "CatBoost": {
            "estimator": CatBoostClassifier(
                depth=4,
                learning_rate=0.05,
                iterations=300,
                verbose=0,
                scale_pos_weight=neg_pos_ratio,
                random_seed=42,
                allow_writing_files=False
            ),
            "param_grid": {
                "depth": [4, 6, 8],
                "learning_rate": [0.03, 0.05, 0.1],
                "iterations": [200, 300, 500]
            }
        },

        # ==========
        # XGBoost / XGBClassifier
        # ==========
        "XGBoost": {
            "estimator": XGBClassifier(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                scale_pos_weight=neg_pos_ratio,
                eval_metric='logloss',
                use_label_encoder=False,
                n_jobs=-1,
                random_state=42
            ),
            "param_grid": {
                "n_estimators": [200, 400],
                "learning_rate": [0.03, 0.05],
                "max_depth": [3, 4, 5],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
                "reg_lambda": [1.0, 2.0]
            }
        }
    }
    return models_and_grid


def formulate_name_by_model(model_name, params):
    """根据 base model 名字 + 某个参数组合，生成唯一 name"""
    if not params:
        return model_name
    param_str = ",".join(f"{k}={params[k]}" for k in sorted(params))
    return f"{model_name}({param_str})"

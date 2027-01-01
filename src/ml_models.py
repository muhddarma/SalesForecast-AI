from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from xgboost import XGBRegressor


def build_model_registry(random_seed=42):

    return {
        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ]),

        "random_forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=random_seed,
            n_jobs=-1
        ),

        "extra_trees": ExtraTreesRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=random_seed,
            n_jobs=-1
        ),

        "hist_gradient_boosting":
            HistGradientBoostingRegressor(
                max_iter=150,
                learning_rate=0.06,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=random_seed
            ),

        "xgboost": XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            objective="reg:squarederror",
            random_state=random_seed,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0
        )
    }

"""Meta-learners for conditional average treatment effects (uplift).

All learners share the same interface: ``fit(X, t, y)`` and
``predict_uplift(X)``, where the uplift is the estimated change in
conversion probability caused by the promotion. The base models are
LightGBM, with scikit-learn's logistic regression for the propensity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from uplift.data import CATEGORICAL, FEATURES

# Small trees with large leaves. I compared three settings on the validation
# split; deeper trees fit noise in the difference between the two arms.
CLF_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "min_child_samples": 300,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
    "n_jobs": 2,
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix with categorical columns as pandas categories."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def _clf(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**CLF_PARAMS, random_state=seed)


def _reg(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**CLF_PARAMS, random_state=seed)


def _proba(model: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


@dataclass
class ResponseModel:
    """Not an uplift model: P(buy | promotion). The classic 'target likely buyers' approach.

    Included as a baseline because it is what many teams do, and it tends to
    target sure things.
    """

    seed: int = 0
    model: lgb.LGBMClassifier | None = None
    name: str = "response_model"

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> ResponseModel:
        """Fit on treated customers only."""
        self.model = _clf(self.seed).fit(X[t == 1], y[t == 1])
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Returns the purchase probability, used as a ranking score."""
        return _proba(self.model, X)


@dataclass
class SLearner:
    """One model with the treatment flag as a feature; uplift = f(x, 1) - f(x, 0)."""

    seed: int = 0
    model: lgb.LGBMClassifier | None = None
    name: str = "s_learner"

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> SLearner:
        """Fit one classifier on features plus treatment."""
        self.model = _clf(self.seed).fit(X.assign(treatment=t), y)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Difference of predictions with treatment set to 1 and to 0."""
        p1 = _proba(self.model, X.assign(treatment=1))
        p0 = _proba(self.model, X.assign(treatment=0))
        return p1 - p0


@dataclass
class TLearner:
    """Separate models for treated and control; uplift = mu1(x) - mu0(x)."""

    seed: int = 0
    mu0: lgb.LGBMClassifier | None = None
    mu1: lgb.LGBMClassifier | None = None
    name: str = "t_learner"

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> TLearner:
        """Fit one classifier per arm."""
        self.mu0 = _clf(self.seed).fit(X[t == 0], y[t == 0])
        self.mu1 = _clf(self.seed + 1).fit(X[t == 1], y[t == 1])
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predicted conversion probability without and with the promotion."""
        return _proba(self.mu0, X), _proba(self.mu1, X)

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """mu1 - mu0."""
        p0, p1 = self.predict_outcomes(X)
        return p1 - p0


@dataclass
class XLearner:
    """X-learner (Kunzel et al., 2019).

    Stage 1 is a T-learner. Stage 2 regresses imputed individual effects:
    ``y - mu0(x)`` for treated and ``mu1(x) - y`` for control, one model per
    arm. The two are blended with the propensity score g(x):
    ``tau(x) = g(x) * tau0(x) + (1 - g(x)) * tau1(x)``.
    """

    seed: int = 0
    stage1: TLearner = field(default_factory=TLearner)
    tau0: lgb.LGBMRegressor | None = None
    tau1: lgb.LGBMRegressor | None = None
    propensity: PropensityModel | None = None
    name: str = "x_learner"

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> XLearner:
        """Fit both stages and the propensity model."""
        self.stage1 = TLearner(self.seed).fit(X, t, y)
        p0, p1 = self.stage1.predict_outcomes(X)
        d1 = y[t == 1] - p0[t == 1]
        d0 = p1[t == 0] - y[t == 0]
        self.tau1 = _reg(self.seed + 2).fit(X[t == 1], d1)
        self.tau0 = _reg(self.seed + 3).fit(X[t == 0], d0)
        self.propensity = PropensityModel().fit(X, t)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Propensity-weighted blend of the two stage-2 models."""
        g = self.propensity.predict(X)
        return g * self.tau0.predict(X) + (1 - g) * self.tau1.predict(X)


@dataclass
class DRLearner:
    """DR-learner: two outcome models plus a propensity model (AIPW pseudo-outcome).

    With cross-fitting, each row gets outcome predictions from models that did
    not see it. The pseudo-outcome
    ``mu1 - mu0 + t (y - mu1) / e - (1 - t) (y - mu0) / (1 - e)`` has the
    true uplift as its expectation if either the outcome models or the
    propensity are right; a final regressor smooths it.
    """

    seed: int = 0
    n_folds: int = 2
    final: lgb.LGBMRegressor | None = None
    name: str = "dr_learner"

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> DRLearner:
        """Cross-fit nuisance models and fit the final effect model."""
        pseudo = np.zeros(len(y))
        folds = KFold(self.n_folds, shuffle=True, random_state=self.seed)
        for fit_idx, pred_idx in folds.split(X):
            Xf, tf, yf = X.iloc[fit_idx], t[fit_idx], y[fit_idx]
            outcome = TLearner(self.seed).fit(Xf, tf, yf)
            prop = PropensityModel().fit(Xf, tf)
            Xp = X.iloc[pred_idx]
            mu0, mu1 = outcome.predict_outcomes(Xp)
            e = np.clip(prop.predict(Xp), 0.05, 0.95)
            tp, yp = t[pred_idx], y[pred_idx]
            pseudo[pred_idx] = mu1 - mu0 + tp * (yp - mu1) / e - (1 - tp) * (yp - mu0) / (1 - e)
        self.final = _reg(self.seed + 4).fit(X, pseudo)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Final model prediction."""
        return self.final.predict(X)


class PropensityModel:
    """Logistic regression for P(treatment | x) on one-hot, standardised features.

    In a randomized campaign this should come out close to the treatment
    share for everyone; it is estimated anyway so the learners also work on
    data where assignment was not perfectly random.
    """

    def fit(self, X: pd.DataFrame, t: np.ndarray) -> PropensityModel:
        """Learn the encoding, scaling and coefficients."""
        num = pd.get_dummies(X, columns=CATEGORICAL, dtype=float)
        self.columns = num.columns
        self.mean = num.mean()
        self.std = num.std().replace(0, 1)
        self.model = LogisticRegression(max_iter=1000).fit(self._encode(X), t)
        return self

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        num = pd.get_dummies(X, columns=CATEGORICAL, dtype=float)
        num = num.reindex(columns=self.columns, fill_value=0.0)
        return ((num - self.mean) / self.std).to_numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Estimated probability of being treated."""
        return self.model.predict_proba(self._encode(X))[:, 1]


LEARNERS = {
    "response_model": ResponseModel,
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "dr_learner": DRLearner,
}

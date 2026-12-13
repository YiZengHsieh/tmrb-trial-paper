"""CARD decoder and the 20 comparison decoders used in the paper."""
import numpy as np
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import NMF
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .riemann import mean_riemann, shrink, tangent_space
from .synth import rest_statistics, synthesize


class CARD:
    """Covariance-Additive Riemannian Decoder.

    1) spatial compression W (d virtual channels) learned from single-DoF covariances,
    2) covariance-additive synthesis of multi-DoF windows,
    3) tangent-space mapping at the Karcher mean, 4) ridge regression.
    Temporal Kalman smoothing is applied outside (see card.kalman).
    """

    def __init__(self, d=24, n_synth=3.0, kmax=4, gamma=0.05, synth=True, alphas=None,
                 head="ridge", seed=0):
        self.d, self.n_synth, self.kmax, self.gamma = d, n_synth, kmax, gamma
        self.synth, self.head, self.seed = synth, head, seed
        self.alphas = alphas if alphas is not None else np.logspace(-2, 4, 13)

    def _compress(self, C):
        return shrink(self.W_.T @ C @ self.W_, self.gamma)

    def fit(self, covs, forces, groups):
        rng = np.random.default_rng(self.seed)
        scale = np.trace(covs, axis1=1, axis2=2).mean() / covs.shape[1]
        self.scale_ = scale
        covs = covs / scale
        if self.d is None or self.d >= covs.shape[1]:
            self.W_ = np.eye(covs.shape[1])
        else:
            w, V = np.linalg.eigh(covs.mean(0))
            self.W_ = V[:, ::-1][:, : self.d]
        Cc = self._compress(covs)
        X, Y = Cc, forces
        if self.synth:
            rest = rest_statistics(Cc, forces)
            Cs, Fs, _ = synthesize(Cc, forces, groups, int(self.n_synth * len(Cc)), rng,
                                   kmax=self.kmax, rest=rest, mode="cov")
            X, Y = np.concatenate([Cc, Cs]), np.concatenate([forces, Fs])
        sub = X[rng.choice(len(X), size=min(len(X), 2000), replace=False)]
        self.P_ = mean_riemann(sub)
        T = tangent_space(X, self.P_)
        self.sc_ = StandardScaler().fit(T)
        T = self.sc_.transform(T)
        if self.head == "ridge":
            self.reg_ = RidgeCV(alphas=self.alphas).fit(T, Y)
        else:
            self.reg_ = make_mlp().fit(T, Y)
        return self

    def features(self, covs):
        return self.sc_.transform(tangent_space(self._compress(covs / self.scale_), self.P_))

    def predict(self, covs):
        return self.reg_.predict(self.features(covs))


class NMFSynergy:
    """Muscle-synergy regression: NMF of RMS, then linear map of activations to force."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, Y):
        self.nmf_ = NMF(self.k, init="nndsvda", max_iter=500, random_state=0)
        H = self.nmf_.fit_transform(np.maximum(X, 0))
        self.lr_ = Ridge(1e-3).fit(H, Y)
        return self

    def predict(self, X):
        return self.lr_.predict(self.nmf_.transform(np.maximum(X, 0)))


class CascadeForest:
    """Two-level cascade forest (gcForest-style 'deep forest'), outputs of level 1 are
    concatenated to the input of level 2."""

    def __init__(self, n=100):
        self.n = n

    def fit(self, X, Y):
        self.l1 = [RandomForestRegressor(self.n, min_samples_leaf=3, n_jobs=2, random_state=0),
                   ExtraTreesRegressor(self.n, min_samples_leaf=3, n_jobs=2, random_state=1)]
        Z = np.hstack([m.fit(X, Y).predict(X) for m in self.l1])
        self.l2 = [RandomForestRegressor(self.n, min_samples_leaf=3, n_jobs=2, random_state=2),
                   ExtraTreesRegressor(self.n, min_samples_leaf=3, n_jobs=2, random_state=3)]
        X2 = np.hstack([X, Z])
        for m in self.l2:
            m.fit(X2, Y)
        return self

    def predict(self, X):
        Z = np.hstack([m.predict(X) for m in self.l1])
        X2 = np.hstack([X, Z])
        return np.mean([m.predict(X2) for m in self.l2], axis=0)


def make_mlp():
    return MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=1e-3, max_iter=300,
                        early_stopping=True, random_state=0)


def scaled(m):
    return make_pipeline(StandardScaler(), m)


def rms_baselines():
    """Classical regressors on the 256-channel RMS activation vector (trained on 1-DoF only)."""
    return {
        "LR": scaled(LinearRegression()),
        "Ridge": scaled(Ridge(10.0)),
        "Lasso": scaled(Lasso(1e-3, max_iter=5000)),
        "ElasticNet": scaled(ElasticNet(1e-3, l1_ratio=0.5, max_iter=5000)),
        "PLS": scaled(PLSRegression(10)),
        "BayesRidge": scaled(MultiOutputRegressor(BayesianRidge())),
        "KRR-RBF": scaled(KernelRidge(alpha=1.0, kernel="rbf", gamma=1.0 / 256)),
        "SVR-RBF": scaled(MultiOutputRegressor(SVR(C=1.0, epsilon=0.02))),
        "kNN": scaled(KNeighborsRegressor(10, weights="distance")),
        "DTree": DecisionTreeRegressor(min_samples_leaf=5, random_state=0),
        "RF": RandomForestRegressor(100, min_samples_leaf=3, max_features=0.3, n_jobs=2, random_state=0),
        "ExtraTrees": ExtraTreesRegressor(100, min_samples_leaf=3, max_features=0.3, n_jobs=2, random_state=0),
        "HistGB": MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=200, random_state=0)),
        "MLP": scaled(make_mlp()),
        "NMF-Syn": NMFSynergy(10),
    }


def fresh(m):
    try:
        return clone(m)
    except Exception:  # noqa: BLE001
        return type(m)(**{k: v for k, v in m.__dict__.items() if not k.endswith("_")})

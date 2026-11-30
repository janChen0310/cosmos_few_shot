"""The ridge probe of Fig. 2: how much of the scene a linear map can read out of a frozen representation.

X [N, d] holds one representation of the N demonstration frames of a task, Y [N, q] the object / goal state in the
same frames (positions, joint angles, axes; see labels/ in the dataset).  The probe predicts Y from X by ridge
regression and scores demonstrations it never saw with one number, the held-out R2.  Like CLIP's linear probe (Radford
et al., 2021), it chooses its regularization on validation data and is refit on train + validation before it is tested.

Step 1, the choice of frames, is already made in the dataset's features/ and labels/.  Everything is float64 NumPy.

2. Folds.  Whole demonstrations are dealt into 5 folds, so a test frame never has neighbouring frames of its own
   demonstration among the fitted ones.  Test fold f uses fold (f + 1) mod 5 for validation and trains on the rest.
3. Scale.  Features are scaled as the policies' first layer (BatchNorm) would, with the mean and variance of the rows
   each fit uses.  Targets are z-scored with the train + validation statistics, so that dimensions in different units
   count equally.  Test rows enter neither.
4. Ridge with an unpenalized intercept.  One penalty per fold for all target dimensions: the one with the smallest
   validation error after a fit on the training folds.  Then a refit on train + validation.
5. R2 = 1 - (squared error) / (squared error of predicting the train + validation mean), pooled over folds and
   target dimensions.  It is 1 for a perfect probe, about 0 for an uninformative one, and it can be negative.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from cosmos_few_shot.data import feature_matrix, load_labels, parse_window_id

N_FOLDS = 5
FOLD_SEED = 0
SCALE_EPS = 1e-5                     # BatchNorm's epsilon (the PyTorch default)
LAMBDAS = np.logspace(-6, 6, 97)     # ridge penalties: 1e-6 to 1e6, 8 per decade (the grid of CLIP's linear probe)


def make_folds(names: Iterable[str]) -> np.ndarray:
    """The probe fold (0-4) of every window id, e.g. 'mw_hammer_ep000003_t000012' (demonstration 3, step 12).

    The sorted unique demonstration ids are shuffled with a fixed seed and dealt round-robin into the folds.  The
    folds therefore depend only on which demonstrations occur, not on how many frames they have or on row order.
    """
    episodes = [parse_window_id(str(name))[0] for name in names]
    shuffled = np.random.default_rng(FOLD_SEED).permutation(np.unique(episodes))
    fold_of = {episode: i % N_FOLDS for i, episode in enumerate(shuffled.tolist())}
    return np.array([fold_of[episode] for episode in episodes])


def standardize(fit: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale the columns of both blocks by (x - mean) / sqrt(variance + 1e-5), with the statistics of `fit`.

    Without the epsilon, a channel that hardly varies in `fit` (a ReLU unit that fires in one frame) would be blown
    up in `new`.
    """
    mean = fit.mean(axis=0)
    fit = fit - mean
    scale = np.sqrt((fit * fit).mean(axis=0) + SCALE_EPS)
    return fit / scale, (new - mean) / scale


def ridge_system(F: np.ndarray, Z: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, S, B) such that the ridge prediction at penalty lambda is A (S + lambda I)^-1 B.

    F [n, d] are the fitted rows and Z [n, q] their targets, both centered; Q [m, d] are the rows to predict.  The
    primal system (S is d x d) and the dual one (n x n) give the same prediction, so the smaller one is solved:
    Cosmos features have d = 4,096 or 16,384 columns but at most n = 2,444 fitted rows.
    """
    n, d = F.shape
    if n < d:
        return Q @ F.T, F @ F.T, Z
    return Q, F.T @ F, F.T @ Z


def choose_lambda(X_train: np.ndarray, Z_train: np.ndarray, X_val: np.ndarray, Z_val: np.ndarray) -> float:
    """The penalty in LAMBDAS with the smallest squared error on the validation rows (the first one on a tie).

    One eigendecomposition of the system serves all 97 penalties.
    """
    F, Q = standardize(X_train, X_val)
    intercept = Z_train.mean(axis=0)
    A, S, B = ridge_system(F, Z_train - intercept, Q)
    eigenvalues, U = np.linalg.eigh(S)
    eigenvalues = eigenvalues.clip(min=0)       # round-off can make a zero eigenvalue slightly negative
    AU, UB = A @ U, U.T @ B
    errors = [((AU @ (UB / (eigenvalues + lam)[:, None]) + intercept - Z_val) ** 2).sum() for lam in LAMBDAS]
    return float(LAMBDAS[np.argmin(errors)])


def ridge_predict(X_fit: np.ndarray, Z_fit: np.ndarray, X_new: np.ndarray, lam: float) -> np.ndarray:
    """Fit ridge on (X_fit, Z_fit) at one penalty and predict the targets of X_new."""
    F, Q = standardize(X_fit, X_new)
    intercept = Z_fit.mean(axis=0)
    A, S, B = ridge_system(F, Z_fit - intercept, Q)
    S[np.diag_indices_from(S)] += lam
    return A @ np.linalg.solve(S, B) + intercept


def ridge_probe(X: np.ndarray, Y: np.ndarray, folds: np.ndarray) -> dict:
    """Probe the targets Y [N, q] from the features X [N, d]: {"r2": held-out R2, "lambdas": penalty of each fold}.

    folds [N] is the fold (0-4) of each row, from make_folds.
    """
    X, Y, folds = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64), np.asarray(folds)
    if not len(X) == len(Y) == len(folds):
        raise ValueError(f"X has {len(X)} rows, Y {len(Y)} and folds {len(folds)}")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("X or Y holds non-finite values")
    squared_error = squared_error_of_mean = 0.0
    lambdas = []
    for f in range(N_FOLDS):
        test, val = folds == f, folds == (f + 1) % N_FOLDS
        fit = ~test                             # train + validation
        train = fit & ~val
        Z = (Y - Y[fit].mean(axis=0)) / Y[fit].std(axis=0)
        lam = choose_lambda(X[train], Z[train], X[val], Z[val])
        prediction = ridge_predict(X[fit], Z[fit], X[test], lam)
        squared_error += float(((Z[test] - prediction) ** 2).sum())
        squared_error_of_mean += float((Z[test] ** 2).sum())    # the train + validation mean is 0 in z-units
        lambdas.append(lam)
    return {"r2": 1.0 - squared_error / squared_error_of_mean, "lambdas": lambdas}


def probe_targets(root: Path, benchmark: str, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(names, Y, folds) of a task's probe frames.  The folds are recomputed and must equal the stored ones."""
    labels = load_labels(root, benchmark, task)
    folds = make_folds(labels["names"])
    if not np.array_equal(folds, labels["fold"]):
        raise ValueError(f"{benchmark}/{task}: the folds made from the window ids differ from those in labels/")
    return labels["names"], labels["obj"], folds


def probe_method(root: Path, benchmark: str, task: str, method: str) -> dict:
    """`ridge_probe` of one method's features on one task: one point of Fig. 2a before averaging over tasks."""
    names, Y, folds = probe_targets(root, benchmark, task)
    feature_names, X = feature_matrix(root, benchmark, task, method)
    if not np.array_equal(feature_names, names):
        raise ValueError(f"{benchmark}/{task}: the {method} features and the labels hold different frames")
    return ridge_probe(X, Y, folds)

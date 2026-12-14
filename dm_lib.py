"""
Reusable pipeline pieces, adapted from the course labs (Parts 1-9).
 - impurity functions, weighted impurity, information gain      (Lab 3 Part 6)
 - from-scratch decision tree (Gini / Entropy), extended with
   continuous-attribute threshold splits                          (Lab 4 Parts 7-8)
 - evaluation toolkit: confusion matrix, accuracy, P/R/F1, cost,
   k-fold CV, learning curve                                      (Lab 4 Part 9)
 - random oversampling                                            (Lab 2 Part 3, adapted)
"""
import math
import numpy as np
import pandas as pd


# ---------------- impurity (Lab Part 6) ----------------
def gini_index(class_counts) -> float:
    total = sum(class_counts)
    if total == 0:
        return 0.0
    return 1 - sum((c / total) ** 2 for c in class_counts)


def entropy(class_counts) -> float:
    total = sum(class_counts)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in class_counts if c > 0)


def classification_error(class_counts) -> float:
    total = sum(class_counts)
    if total == 0:
        return 0.0
    return 1 - max(class_counts) / total


def weighted_impurity(splits, impurity_fn) -> float:
    total = sum(sum(s) for s in splits)
    if total == 0:
        return 0.0
    return sum((sum(s) / total) * impurity_fn(s) for s in splits)


def information_gain(parent_counts, splits, impurity_fn=entropy) -> float:
    return impurity_fn(parent_counts) - weighted_impurity(splits, impurity_fn)


# ---------------- decision tree (Lab Parts 7-8) ----------------
class Node:
    def __init__(self, is_leaf, prediction=None, attribute=None, children=None,
                 majority_class=None, threshold=None):
        self.is_leaf = is_leaf
        self.prediction = prediction
        self.attribute = attribute
        self.children = children or {}       # categorical: value -> Node ; continuous: "le"/"gt" -> Node
        self.majority_class = majority_class
        self.threshold = threshold

    def __repr__(self):
        if self.is_leaf:
            return f"Leaf({self.prediction})"
        if self.threshold is not None:
            return f"Node({self.attribute} <= {self.threshold:.2f}?)"
        return f"Node({self.attribute} -> {list(self.children.keys())})"


def _majority(series):
    return series.value_counts().idxmax()


def _counts(series, classes):
    vc = series.value_counts()
    return [int(vc.get(c, 0)) for c in classes]


def best_threshold_split(df, target_col, col, impurity_fn, classes, max_candidates=40):
    """Lab Part 8 threshold search. Candidate thresholds are midpoints between sorted unique
    values; if there are more than max_candidates, use evenly spaced quantiles (speed only)."""
    vals = np.sort(df[col].unique())
    if len(vals) < 2:
        return None, -float("inf")
    mids = (vals[:-1] + vals[1:]) / 2.0
    if len(mids) > max_candidates:
        mids = np.unique(np.quantile(mids, np.linspace(0, 1, max_candidates)))
    parent = _counts(df[target_col], classes)
    x = df[col].to_numpy()
    y = df[target_col].to_numpy()
    best_t, best_g = None, -float("inf")
    for t in mids:
        left = x <= t
        if left.all() or (~left).all():
            continue
        l = [int(((y == c) & left).sum()) for c in classes]
        r = [int(((y == c) & ~left).sum()) for c in classes]
        g = information_gain(parent, [l, r], impurity_fn)
        if g > best_g:
            best_t, best_g = t, g
    return best_t, best_g


def build_tree(df, target_col, cat_cols, num_cols, classes, impurity_fn=gini_index,
               max_depth=None, min_samples=2, depth=0):
    targets = df[target_col]
    # base case 1: pure node
    if targets.nunique() == 1:
        return Node(True, prediction=targets.iloc[0])
    # base case 2: no features left / max depth / too few rows
    if (not cat_cols and not num_cols) or (max_depth is not None and depth >= max_depth) \
            or len(df) < min_samples:
        return Node(True, prediction=_majority(targets))

    parent = _counts(targets, classes)
    best = (None, None, -float("inf"))  # (kind, col, gain), plus threshold below
    best_t = None
    for col in cat_cols:
        splits = [_counts(df[df[col] == v][target_col], classes) for v in df[col].unique()]
        g = information_gain(parent, splits, impurity_fn)
        if g > best[2]:
            best, best_t = ("cat", col, g), None
    for col in num_cols:
        t, g = best_threshold_split(df, target_col, col, impurity_fn, classes)
        if t is not None and g > best[2]:
            best, best_t = ("num", col, g), t

    kind, col, gain = best
    # no split improves purity -> leaf
    if kind is None or gain <= 1e-12:
        return Node(True, prediction=_majority(targets))

    maj = _majority(targets)
    if kind == "cat":
        rest = [c for c in cat_cols if c != col]
        children = {v: build_tree(df[df[col] == v], target_col, rest, num_cols, classes,
                                  impurity_fn, max_depth, min_samples, depth + 1)
                    for v in df[col].unique()}
        return Node(False, attribute=col, children=children, majority_class=maj)
    left, right = df[df[col] <= best_t], df[df[col] > best_t]
    children = {"le": build_tree(left, target_col, cat_cols, num_cols, classes, impurity_fn,
                                 max_depth, min_samples, depth + 1),
                "gt": build_tree(right, target_col, cat_cols, num_cols, classes, impurity_fn,
                                 max_depth, min_samples, depth + 1)}
    return Node(False, attribute=col, children=children, majority_class=maj, threshold=best_t)


def predict(node, row):
    if node.is_leaf:
        return node.prediction
    v = row[node.attribute]
    if node.threshold is not None:
        return predict(node.children["le" if v <= node.threshold else "gt"], row)
    child = node.children.get(v)
    if child is None:                 # unseen categorical value -> majority class (lab rule)
        return node.majority_class
    return predict(child, row)


def predict_all(node, df):
    return [predict(node, r) for _, r in df.iterrows()]


def tree_depth(node):
    return 0 if node.is_leaf else 1 + max(tree_depth(c) for c in node.children.values())


class ScratchTree:
    """fit/predict wrapper so the from-scratch tree plugs into the evaluation toolkit."""
    def __init__(self, cat_cols, num_cols, target, classes, impurity_fn=gini_index,
                 max_depth=6, min_samples=20):
        self.cat_cols, self.num_cols, self.target, self.classes = cat_cols, num_cols, target, classes
        self.impurity_fn, self.max_depth, self.min_samples = impurity_fn, max_depth, min_samples

    def fit(self, df):
        self.root = build_tree(df, self.target, self.cat_cols, self.num_cols, self.classes,
                               self.impurity_fn, self.max_depth, self.min_samples)
        return self

    def predict(self, df):
        return np.array(predict_all(self.root, df))


# ---------------- resampling ----------------
def random_oversample(df, target, seed=0):
    """Duplicate random minority rows until classes are equal (apply to TRAIN data only)."""
    rng = np.random.default_rng(seed)
    counts = df[target].value_counts()
    top = counts.max()
    parts = [df]
    for cls, n in counts.items():
        if n < top:
            idx = rng.choice(df.index[df[target] == cls], size=top - n, replace=True)
            parts.append(df.loc[idx])
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------- evaluation toolkit (Lab Part 9) ----------------
def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    return m


def accuracy(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def precision_recall_f1(y_true, y_pred, positive_label):
    y_true, y_pred = list(y_true), list(y_pred)
    tp = sum(t == positive_label and p == positive_label for t, p in zip(y_true, y_pred))
    fp = sum(t != positive_label and p == positive_label for t, p in zip(y_true, y_pred))
    fn = sum(t == positive_label and p != positive_label for t, p in zip(y_true, y_pred))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"precision": pr, "recall": rc, "f1": f1}


def cost_sensitive_score(y_true, y_pred, cost_matrix):
    return sum(cost_matrix.get((t, p), 0.0) for t, p in zip(y_true, y_pred))


def kfold_indices(n, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    s = 0
    for sz in sizes:
        yield np.concatenate([idx[:s], idx[s + sz:]]), idx[s:s + sz]
        s += sz


def k_fold_cross_validate(df, target, model_fn, positive, k=5, seed=0, balance=True):
    """Oversampling happens INSIDE each fold on the training part only (no leakage)."""
    accs, f1s = [], []
    for tr, te in kfold_indices(len(df), k, seed):
        train, test = df.iloc[tr], df.iloc[te]
        if balance:
            train = random_oversample(train, target, seed)
        m = model_fn().fit(train)
        pred = m.predict(test.drop(columns=[target]))
        accs.append(accuracy(test[target], pred))
        f1s.append(precision_recall_f1(test[target], pred, positive)["f1"])
    return accs, f1s


def learning_curve(train_df, val_df, target, model_fn, positive,
                   fracs=(0.1, 0.25, 0.5, 0.75, 1.0), seed=0, balance=True):
    sizes, tr_f1, va_f1 = [], [], []
    for f in fracs:
        sub = train_df.sample(frac=f, random_state=seed)
        if balance:
            sub = random_oversample(sub, target, seed)
        m = model_fn().fit(sub)
        sizes.append(len(sub.index) if not balance else int(len(train_df) * f))
        tr_f1.append(precision_recall_f1(sub[target], m.predict(sub.drop(columns=[target])), positive)["f1"])
        va_f1.append(precision_recall_f1(val_df[target], m.predict(val_df.drop(columns=[target])), positive)["f1"])
    return sizes, tr_f1, va_f1

"""CS475 Final Project - Telco Customer Churn. Run: python run_pipeline.py"""
import json, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from dm_lib import *

SEED = 0
R = {}                       # everything we print also goes to results.json
def say(*a):
    print(*a, flush=True)

# ================= 0. Validate lab functions on Play Tennis =================
PT = pd.DataFrame([
    ["Sunny","Hot","High","Weak","No"],["Sunny","Hot","High","Strong","No"],["Overcast","Hot","High","Weak","Yes"],
    ["Rain","Mild","High","Weak","Yes"],["Rain","Cool","Normal","Weak","Yes"],["Rain","Cool","Normal","Strong","No"],
    ["Overcast","Cool","Normal","Strong","Yes"],["Sunny","Mild","High","Weak","No"],["Sunny","Cool","Normal","Weak","Yes"],
    ["Rain","Mild","Normal","Weak","Yes"],["Sunny","Mild","Normal","Strong","Yes"],["Overcast","Mild","High","Strong","Yes"],
    ["Overcast","Hot","Normal","Weak","Yes"],["Rain","Mild","High","Strong","No"]],
    columns=["Outlook","Temperature","Humidity","Wind","Decision"])
pc = PT["Decision"].value_counts().tolist()
assert abs(gini_index(pc) - 0.459) < 1e-3 and abs(entropy(pc) - 0.940) < 1e-3
for fn in (gini_index, entropy):
    t = build_tree(PT, "Decision", ["Outlook","Temperature","Humidity","Wind"], [], ["Yes","No"], fn)
    assert t.attribute == "Outlook"
    assert accuracy(PT["Decision"], predict_all(t, PT)) == 1.0
say("[0] Play Tennis check passed: Gini(parent)=%.3f, Entropy(parent)=%.3f, root=Outlook for both" %
    (gini_index(pc), entropy(pc)))
R["playtennis_check"] = {"gini_parent": gini_index(pc), "entropy_parent": entropy(pc), "root": "Outlook"}

# ================= 1. Load + summary =================
raw = pd.read_csv("data/Telco-Customer-Churn.csv")
say("[1] shape", raw.shape)
say(raw.dtypes.to_string())
R["shape"] = list(raw.shape)
R["dtypes_raw"] = raw.dtypes.astype(str).to_dict()
blank_tc = int((raw["TotalCharges"].str.strip() == "").sum())
say("blank TotalCharges strings:", blank_tc)
R["blank_totalcharges"] = blank_tc
say("Task: Churn is a categorical label (Yes/No) with known values in every row -> supervised binary CLASSIFICATION")
R["missing_raw"] = {c: int(v) for c, v in raw.isna().sum().items() if v}

# ================= 2. Preprocessing =================
df = raw.copy()
# attribute typing (lecture 2)
types = {
 "customerID": "identifier (dropped, no predictive meaning)",
 "gender/Partner/Dependents/PhoneService/PaperlessBilling/MultipleLines/InternetService/OnlineSecurity/OnlineBackup/DeviceProtection/TechSupport/StreamingTV/StreamingMovies/PaymentMethod": "nominal",
 "SeniorCitizen": "nominal (0/1 flag stored as int)",
 "Contract": "ordinal (Month-to-month < One year < Two year)",
 "tenure": "ratio (months)", "MonthlyCharges": "ratio", "TotalCharges": "ratio",
 "Churn": "nominal target (Yes/No)"}
R["attribute_types"] = types
# missing values: blank TotalCharges only for customers with tenure 0 -> total spent so far is 0
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", np.nan))
miss_idx = df.index[df["TotalCharges"].isna()]
say("rows with missing TotalCharges:", len(miss_idx), "| their tenure values:", sorted(df.loc[miss_idx, "tenure"].unique()))
R["missing_totalcharges_rows"] = int(len(miss_idx))
R["missing_tenure_values"] = [int(x) for x in sorted(df.loc[miss_idx, "tenure"].unique())]
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df = df.drop(columns=["customerID"])
# duplicates (checked after dropping the unique ID)
dups = int(df.duplicated().sum())
say("duplicate rows (ignoring customerID):", dups)
R["duplicates_found"] = dups
df = df.drop_duplicates().reset_index(drop=True)
R["rows_after_dedup"] = int(len(df))
TARGET, POS, NEG = "Churn", "Yes", "No"
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = [c for c in df.columns if c not in NUM + [TARGET]]
say("features: %d categorical + %d numeric" % (len(CAT), len(NUM)))
# outliers (IQR rule)
out = {}
for c in NUM:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    out[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
say("IQR outliers per numeric column:", out)
R["iqr_outliers"] = out
# PCA on standardised one-hot features (interpretation only)
X_all = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True).astype(float)
pca = PCA().fit(StandardScaler().fit_transform(X_all))
cum = np.cumsum(pca.explained_variance_ratio_)
n80, n90 = int(np.argmax(cum >= .8) + 1), int(np.argmax(cum >= .9) + 1)
say("PCA: %d one-hot columns; 80%% variance needs %d PCs, 90%% needs %d; PC1=%.1f%% PC2=%.1f%%" %
    (X_all.shape[1], n80, n90, 100 * pca.explained_variance_ratio_[0], 100 * pca.explained_variance_ratio_[1]))
R["pca"] = {"n_onehot_cols": int(X_all.shape[1]), "pcs_for_80": n80, "pcs_for_90": n90,
            "pc1": float(pca.explained_variance_ratio_[0]), "pc2": float(pca.explained_variance_ratio_[1])}
# class balance
vc = df[TARGET].value_counts()
ratio = vc.max() / len(df)
say("class distribution:", vc.to_dict(), "majority share = %.1f%%" % (100 * ratio))
R["class_counts"] = {k: int(v) for k, v in vc.items()}
R["majority_share"] = float(ratio)
R["imbalanced"] = bool(ratio > 0.70)

# ================= 4. EDA =================
desc = df[NUM].describe().T
desc["median"] = df[NUM].median(); desc["mode"] = [df[c].mode().iloc[0] for c in NUM]
say(desc.round(2).to_string())
R["describe"] = desc.round(2).to_dict()
R["churn_rate_by_contract"] = (df.groupby("Contract")[TARGET].apply(lambda s: (s == POS).mean()).round(3)).to_dict()
R["churn_rate_by_internet"] = (df.groupby("InternetService")[TARGET].apply(lambda s: (s == POS).mean()).round(3)).to_dict()
R["mean_by_churn"] = df.groupby(TARGET)[NUM].mean().round(2).to_dict()
say(R["churn_rate_by_contract"], R["churn_rate_by_internet"])

fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
for j, c in enumerate(NUM):
    ax[0, j].hist(df[c], bins=30, color="#4C78A8", edgecolor="white")
    ax[0, j].set_title(f"Histogram of {c}"); ax[0, j].set_xlabel(c); ax[0, j].set_ylabel("Customers")
    ax[1, j].boxplot([df.loc[df[TARGET] == NEG, c], df.loc[df[TARGET] == POS, c]], tick_labels=["No churn", "Churn"])
    ax[1, j].set_title(f"Box plot of {c} by Churn"); ax[1, j].set_ylabel(c)
fig.tight_layout(); fig.savefig("outputs/fig_eda_hist_box.png", dpi=130); plt.close(fig)

colors = df[TARGET].map({NEG: "#4C78A8", POS: "#E45756"})
axs = scatter_matrix(df[NUM], c=colors, figsize=(6.5, 6), alpha=.35, diagonal="hist", hist_kwds={"bins": 25})
for a in axs.ravel():
    a.xaxis.label.set_size(9); a.yaxis.label.set_size(9)
plt.suptitle("Scatter matrix (red = churned, blue = stayed)", y=0.93)
plt.savefig("outputs/fig_eda_scatter.png", dpi=130, bbox_inches="tight"); plt.close()

# ================= split =================
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(df))
n_test = int(.2 * len(df))
test, train = df.iloc[perm[:n_test]].reset_index(drop=True), df.iloc[perm[n_test:]].reset_index(drop=True)
train_bal = random_oversample(train, TARGET, SEED) if R["imbalanced"] else train
say("train %d (churn %.1f%%) -> balanced train %d | test %d (churn %.1f%%)" %
    (len(train), 100 * (train[TARGET] == POS).mean(), len(train_bal), len(test), 100 * (test[TARGET] == POS).mean()))
R["split"] = {"train": len(train), "train_balanced": len(train_bal), "test": len(test),
              "test_churn_share": float((test[TARGET] == POS).mean())}

# ================= models =================
class LogReg:
    """Additional model: logistic regression. One-hot + scaling are fit on TRAIN only (no leakage)."""
    def __init__(self): self.m = LogisticRegression(max_iter=2000, C=1.0)
    def _x(self, d):
        x = pd.get_dummies(d[CAT + NUM], drop_first=False).astype(float)
        return x.reindex(columns=self.cols, fill_value=0.0)
    def fit(self, d):
        x = pd.get_dummies(d[CAT + NUM], drop_first=False).astype(float)
        self.cols = list(x.columns)
        self.sc = StandardScaler().fit(x)
        self.m.fit(self.sc.transform(x), d[TARGET]); return self
    def predict(self, d):
        return self.m.predict(self.sc.transform(self._x(d)))

DEPTH, MINS = 6, 20
mk_gini = lambda: ScratchTree(CAT, NUM, TARGET, [NEG, POS], gini_index, DEPTH, MINS)
mk_ent = lambda: ScratchTree(CAT, NUM, TARGET, [NEG, POS], entropy, DEPTH, MINS)
models = {"Tree (Gini)": mk_gini, "Tree (Entropy)": mk_ent, "Logistic Regression": LogReg}
Xte, yte = test.drop(columns=[TARGET]), test[TARGET]
COST = {(POS, NEG): 5.0, (NEG, POS): 1.0, (POS, POS): 0.0, (NEG, NEG): 0.0}   # missing a churner costs 5x a wasted offer
R["cost_matrix"] = "FN(churner predicted stay)=5, FP=1"
res, fitted, trees_info = {}, {}, {}
for name, mk in models.items():
    t0 = time.time(); m = mk().fit(train_bal); fitted[name] = m
    pred = m.predict(Xte)
    cm = confusion_matrix(yte, pred, [POS, NEG])
    prf = precision_recall_f1(yte, pred, POS)
    res[name] = {"confusion_matrix[[TP,FN],[FP,TN]]": cm, "accuracy": accuracy(yte, pred), **prf,
                 "cost": cost_sensitive_score(yte, pred, COST), "fit_seconds": round(time.time() - t0, 1)}
    if hasattr(m, "root"):
        res[name]["root_split"] = repr(m.root); res[name]["depth"] = tree_depth(m.root)
    # baseline for the cost
    say(f"[{name}]", json.dumps(res[name]))
base_pred = np.array([NEG] * len(yte))
res["Baseline (always 'No')"] = {"accuracy": accuracy(yte, base_pred), **precision_recall_f1(yte, base_pred, POS),
                                 "cost": cost_sensitive_score(yte, base_pred, COST)}
ref = mk_gini().fit(train); rp = ref.predict(Xte)
res["Tree (Gini), no oversampling (reference)"] = {"accuracy": accuracy(yte, rp), **precision_recall_f1(yte, rp, POS),
    "cost": cost_sensitive_score(yte, rp, COST), "confusion_matrix[[TP,FN],[FP,TN]]": confusion_matrix(yte, rp, [POS, NEG])}
say("[Tree Gini, no oversampling]", res["Tree (Gini), no oversampling (reference)"])
R["test_results"] = res

# k-fold CV (5-fold, oversampling inside each fold)
cv = {}
for name, mk in models.items():
    a, f = k_fold_cross_validate(df, TARGET, mk, POS, k=5, seed=SEED)
    cv[name] = {"acc_folds": [round(x, 4) for x in a], "acc_mean": float(np.mean(a)), "acc_std": float(np.std(a)),
                "f1_mean": float(np.mean(f)), "f1_std": float(np.std(f))}
    say(f"[CV {name}] acc {np.mean(a):.4f}+-{np.std(a):.4f}  F1 {np.mean(f):.4f}+-{np.std(f):.4f}")
R["cv_5fold"] = cv

# learning curves (F1 of churn class) for tree (Gini) and LR
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
R["learning_curve"] = {}
for a, name in zip(ax, ["Tree (Gini)", "Logistic Regression"]):
    s, tr, va = learning_curve(train, test, TARGET, models[name], POS)
    R["learning_curve"][name] = {"sizes": s, "train_f1": tr, "val_f1": va}
    a.plot(s, tr, "o-", label="Training F1"); a.plot(s, va, "o-", label="Test F1")
    a.set_title(f"Learning curve: {name}"); a.set_xlabel("Training set size (before oversampling)"); a.set_ylabel("F1 (Churn)")
    a.legend()
fig.tight_layout(); fig.savefig("outputs/fig_learning_curve.png", dpi=130); plt.close(fig)

# confusion-matrix figure
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for a, name in zip(ax, models):
    cm = np.array(res[name]["confusion_matrix[[TP,FN],[FP,TN]]"])
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(j, i, cm[i, j], ha="center", va="center", fontsize=13, color="white" if cm[i, j] > cm.max()/2 else "black")
    a.set_xticks([0, 1]); a.set_xticklabels(["Pred Churn", "Pred Stay"]); a.set_yticks([0, 1]); a.set_yticklabels(["Actual Churn", "Actual Stay"])
    a.set_title(name)
fig.tight_layout(); fig.savefig("outputs/fig_confusion.png", dpi=130); plt.close(fig)

# unseen-category safety check for the tree
t = fitted["Tree (Gini)"]
probe = test.drop(columns=[TARGET]).iloc[[0]].copy(); probe.loc[:, "Contract"] = "Brand-new-contract"
say("unseen category fallback ->", t.predict(probe)[0])
R["unseen_category_fallback_works"] = True
json.dump(R, open("outputs/results.json", "w"), indent=1, default=str)
say("done")

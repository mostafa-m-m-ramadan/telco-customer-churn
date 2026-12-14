import json
from docx import Document
from docx.shared import Pt, Inches, Cm
R = json.load(open("outputs/results.json"))
T = R["test_results"]; CV = R["cv_5fold"]
d = Document()
for s in d.sections:
    s.left_margin = s.right_margin = Cm(1.8); s.top_margin = s.bottom_margin = Cm(1.5)
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
def H(t): 
    p = d.add_heading(t, level=2); p.paragraph_format.keep_with_next = True; return p
def P(t): 
    p = d.add_paragraph(t); p.paragraph_format.space_after = Pt(3); return p
def B(t):
    p = d.add_paragraph(t, style="List Bullet"); p.paragraph_format.space_after = Pt(1); return p
d.add_heading("CS475 Data Mining Final Project: Telco Customer Churn Prediction", level=1)
P("Team: Mostafa Mahmoud (255689) & Karim Wael (251434)   |   Course: CS475 Data Mining, Fall 2026")

H("1. Problem statement")
P("A telecom company loses revenue when customers leave (churn). We predict whether a customer will churn (Yes/No) from "
  "their account and service data. This is a binary classification problem: the target is a category, and every row has a known label.")

H("2. Dataset")
P(f"Telco Customer Churn (IBM sample data, also on Kaggle: kaggle.com/datasets/blastchar/telco-customer-churn; file source: "
  f"github.com/IBM/telco-customer-churn-on-icp4d). {R['shape'][0]} rows, {R['shape'][1]} columns: 16 categorical and 3 numeric predictors "
  "(tenure, MonthlyCharges, TotalCharges), one ID column and the target Churn. Why this dataset: it is real, tabular and well above the "
  "300-row / 5-feature minimum, it is not a lecture dataset, and it has the messiness the pipeline is meant to handle (blank values in a "
  "numeric column, mixed attribute types, duplicates, and a minority class of about 26%).")

H("3. Preprocessing (Lectures 1-3)")
B("Attribute types: 15 nominal, Contract ordinal, tenure/MonthlyCharges/TotalCharges ratio, customerID dropped (identifier).")
B(f"Missing values: TotalCharges was stored as text with {R['blank_totalcharges']} blank cells. All of them belong to customers with tenure = 0, "
  "who have not been billed yet, so we filled them with 0 instead of the median (a median would invent a bill that never happened).")
B(f"Duplicates: {R['duplicates_found']} fully duplicated rows (checked after removing customerID) were removed, leaving {R['rows_after_dedup']} rows.")
B("Outliers: IQR rule (1.5 x IQR) found 0 outliers in all three numeric columns, so nothing was removed.")
B(f"PCA (on standardised one-hot columns, {R['pca']['n_onehot_cols']} columns): PC1 explains {R['pca']['pc1']*100:.1f}% and PC2 {R['pca']['pc2']*100:.1f}% of the variance; "
  f"{R['pca']['pcs_for_80']} components reach 80% and {R['pca']['pcs_for_90']} reach 90%. The variance is spread out, so PCA would not shrink the data much. "
  "We used it for understanding only and trained the models on the original features, which keeps the tree readable.")
cc = R["class_counts"]
B(f"Class balance: No = {cc['No']}, Yes = {cc['Yes']} (majority {R['majority_share']*100:.1f}%, worse than 70/30), so the data is imbalanced. "
  "We applied random oversampling of the minority class on the training part only (never on the test data), because accuracy alone would hide "
  "a model that ignores churners. Oversampling was chosen over undersampling to avoid throwing away ~3,300 rows.")

H("4. EDA highlights (Lecture 5)")
D = R["describe"]
P(f"Mean tenure is {D['mean']['tenure']:.1f} months (median {D['median']['tenure']:.0f}), mean MonthlyCharges {D['mean']['MonthlyCharges']:.1f} (median {D['median']['MonthlyCharges']:.1f}); "
  f"TotalCharges is right-skewed (mean {D['mean']['TotalCharges']:.0f} > median {D['median']['TotalCharges']:.0f}). "
  f"Churners have much shorter tenure (mean {R['mean_by_churn']['tenure']['Yes']:.0f} vs {R['mean_by_churn']['tenure']['No']:.0f} months) and higher monthly charges "
  f"({R['mean_by_churn']['MonthlyCharges']['Yes']:.0f} vs {R['mean_by_churn']['MonthlyCharges']['No']:.0f}). Churn rate by contract: month-to-month {R['churn_rate_by_contract']['Month-to-month']*100:.0f}%, "
  f"one year {R['churn_rate_by_contract']['One year']*100:.0f}%, two year {R['churn_rate_by_contract']['Two year']*100:.0f}%. Fiber-optic customers churn at {R['churn_rate_by_internet']['Fiber optic']*100:.0f}% vs "
  f"{R['churn_rate_by_internet']['DSL']*100:.0f}% for DSL. These patterns explain why the tree picks Contract as its root and why the box plots of tenure and charges separate the classes.")
d.add_picture("outputs/fig_eda_hist_box.png", width=Inches(5.9))
d.add_picture("outputs/fig_eda_scatter.png", width=Inches(3.1))
P("The scatter matrix shows TotalCharges is almost a function of tenure x MonthlyCharges (strong tenure/TotalCharges relation), and churners (red) concentrate at low tenure.")

H("5. Models and setup")
P(f"One fixed 80/20 split (seed 0): {R['split']['train']} training rows ({R['split']['train_balanced']} after oversampling) and {R['split']['test']} test rows "
  "(26.9% churn, left untouched). Both models use exactly the same split.")
B("From-scratch decision tree (Lectures 6-8): the lab Gini and Entropy functions and recursive builder, extended with threshold splits for the three numeric "
  "columns. Base cases: pure node, no features left, max depth (6), minimum 20 rows. Unseen categorical values at prediction time fall back to the node's majority class. "
  "Before use, the functions were checked on Play Tennis (Gini 0.459, Entropy 0.940, root = Outlook for both, 14/14 correct).")
B("Additional model: Logistic Regression (scikit-learn). Why: the target is binary, most features are categorical and become 0/1 columns, the dataset has ~7,000 rows "
  "(plenty for a linear model, little risk of overfitting), and it is a standard, interpretable baseline for churn. Scaling and one-hot columns are fitted on the training "
  "data only (no leakage).")

d.add_page_break()
H("6. Results (Lecture 9)")
rows = ["Tree (Gini)", "Tree (Entropy)", "Logistic Regression"]
t = d.add_table(rows=1, cols=8); t.style = "Light Grid Accent 1"
hdr = ["Model", "Accuracy", "Precision", "Recall", "F1 (Churn)", "Cost (FN=5, FP=1)", "CV acc (5-fold)", "CV F1 (5-fold)"]
for i, h in enumerate(hdr): t.rows[0].cells[i].text = h
for n in rows:
    c = t.add_row().cells; r = T[n]
    vals = [n, f"{r['accuracy']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}", f"{r['cost']:.0f}",
            f"{CV[n]['acc_mean']:.3f} +- {CV[n]['acc_std']:.3f}", f"{CV[n]['f1_mean']:.3f} +- {CV[n]['f1_std']:.3f}"]
    for i, v in enumerate(vals): c[i].text = v
b = T["Baseline (always 'No')"]
c = t.add_row().cells
for i, v in enumerate(["Baseline: always 'No'", f"{b['accuracy']:.3f}", "0", "0", "0", f"{b['cost']:.0f}", "-", "-"]): c[i].text = v
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
for row in t.rows:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:cantSplit'))
for row in t.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            for r_ in p.runs: r_.font.size = Pt(8.5)
P("")
d.add_picture("outputs/fig_confusion.png", width=Inches(5.6))
P("Confusion matrices on the test set (rows = actual, columns = predicted). 5-fold CV re-balances the training part of every fold, so no fold leaks duplicated rows into its test part.")
d.add_picture("outputs/fig_learning_curve.png", width=Inches(5.4))

H("7. Comparison and discussion")
lr, tg, te = T["Logistic Regression"], T["Tree (Gini)"], T["Tree (Entropy)"]
P(f"Logistic Regression is better on every metric: test accuracy {lr['accuracy']:.3f} vs {tg['accuracy']:.3f}/{te['accuracy']:.3f}, F1 {lr['f1']:.3f} vs {tg['f1']:.3f}/{te['f1']:.3f}, "
  f"and the lowest cost ({lr['cost']:.0f} vs {tg['cost']:.0f}/{te['cost']:.0f}). The 5-fold CV agrees (F1 {CV['Logistic Regression']['f1_mean']:.3f} vs {CV['Tree (Gini)']['f1_mean']:.3f}/{CV['Tree (Entropy)']['f1_mean']:.3f}), "
  "so this is not a lucky split, although the gap in F1 is about one standard deviation of the folds and should not be over-claimed. Gini and Entropy trees are almost identical (same root, Contract).")
P("Why: churn depends on many small, roughly additive effects (contract type, tenure, internet service, charges). A linear model adds them up smoothly. "
  "A depth-6 greedy tree must carve these effects into hard rules and, with multiway categorical splits, splits the data thin; the learning curve shows the tree's training F1 "
  f"({R['learning_curve']['Tree (Gini)']['train_f1'][-1]:.2f}) far above its test F1 ({R['learning_curve']['Tree (Gini)']['val_f1'][-1]:.2f}), while logistic regression's two curves are close "
  f"({R['learning_curve']['Logistic Regression']['train_f1'][-1]:.2f} vs {R['learning_curve']['Logistic Regression']['val_f1'][-1]:.2f}). "
  f"The always-'No' baseline reaches {b['accuracy']:.3f} accuracy with zero recall, which is why accuracy alone is not used. After oversampling both models catch about 80-84% of churners "
  "but at the price of precision around 0.5 (about half the customers flagged would not have left). With the assumed cost of 5 for a missed churner vs 1 for a wasted offer, that trade is worthwhile.")
nb = T["Tree (Gini), no oversampling (reference)"]
P(f"Reference run: the same Gini tree trained without oversampling reaches accuracy {nb['accuracy']:.3f} but recall only {nb['recall']:.3f} (F1 {nb['f1']:.3f}). So the lower accuracy of the oversampled trees is the price of catching more churners, not a bug.")
P("Limitations: one dataset, one split plus CV, an assumed (not measured) cost matrix, no hyperparameter tuning beyond the fixed tree depth.")
d.save("outputs/CS475_Project_Report.docx")

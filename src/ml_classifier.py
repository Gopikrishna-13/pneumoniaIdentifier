"""
ml_classifier.py
Trains 5 classical ML classifiers on ResNet18 features and saves them.
Called automatically at the end of train.py.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.naive_bayes     import GaussianNB
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import accuracy_score, classification_report

import os
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "ml_models")
CLASSES  = ["NORMAL", "PNEUMONIA"]

# ── Classifier definitions ───────────────────────────────────────────
CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
    "SVM":                 SVC(kernel="rbf", C=1.0, probability=True),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes":         GaussianNB(),
}


def train_ml_classifiers(train_features, train_labels,
                          val_features,   val_labels):
    """
    Train all classifiers, print val accuracy, save to disk.

    Args:
        train_features : np.ndarray (N_train, 512)
        train_labels   : np.ndarray (N_train,)
        val_features   : np.ndarray (N_val, 512)
        val_labels     : np.ndarray (N_val,)
    """
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Scale features (important for LR, SVM, KNN)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_features)
    X_val   = scaler.transform(val_features)
    joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))
    print("\n📐 Feature scaler saved.")

    print("\n" + "="*55)
    print("  ML Classifier Training Results")
    print("="*55)

    results = {}
    for name, clf in CLASSIFIERS.items():
        clf.fit(X_train, train_labels)
        preds = clf.predict(X_val)
        acc   = accuracy_score(val_labels, preds)
        results[name] = acc
        print(f"  {name:<22} Val Acc: {acc*100:.2f}%")
        joblib.dump(clf, os.path.join(SAVE_DIR, f"{name.replace(' ', '_')}.pkl"))

    print("="*55)
    best = max(results, key=results.get)
    print(f"  🏆 Best ML model: {best} ({results[best]*100:.2f}%)")
    print(f"  💾 All ML models saved → model/ml_models/\n")

    return results


def load_ml_classifiers():
    """Load all saved classifiers and scaler from disk."""
    scaler = joblib.load(os.path.join(SAVE_DIR, "scaler.pkl"))
    clfs   = {}
    for name in CLASSIFIERS:
        path = os.path.join(SAVE_DIR, f"{name.replace(' ', '_')}.pkl")
        if os.path.exists(path):
            clfs[name] = joblib.load(path)
    return scaler, clfs


def predict_all(img_features, scaler, clfs):
    """
    Run all classifiers on a single image's feature vector.

    Args:
        img_features : np.ndarray (1, 512)
        scaler       : fitted StandardScaler
        clfs         : dict of {name: classifier}

    Returns:
        votes : dict  {name: {"label": str, "confidence": float}}
    """
    X = scaler.transform(img_features)
    votes = {}
    for name, clf in clfs.items():
        pred  = clf.predict(X)[0]
        label = CLASSES[pred]
        if hasattr(clf, "predict_proba"):
            conf = clf.predict_proba(X)[0][pred]
        else:
            conf = 1.0   # SVM without probability=True fallback
        votes[name] = {"label": label, "confidence": round(float(conf) * 100, 2)}
    return votes

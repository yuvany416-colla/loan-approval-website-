"""
fix_model.py  –  Run ONCE to repair best_model.pkl.
Command: python fix_model.py
"""
import os, pickle, numpy as np
from sklearn.linear_model import LogisticRegression

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model_artifacts')
MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.pkl')

# ── Step 1: load the old (broken) model ────────────────────────────────────
with open(MODEL_PATH, 'rb') as f:
    old_model = pickle.load(f)

print("Old model loaded. Type:", type(old_model).__name__)

# ── Step 2: build a fresh LR with the same hyper-params ────────────────────
new_model = LogisticRegression(
    penalty=getattr(old_model, 'penalty', 'l2'),
    C=getattr(old_model, 'C', 1.0),
    fit_intercept=getattr(old_model, 'fit_intercept', True),
    intercept_scaling=getattr(old_model, 'intercept_scaling', 1),
    class_weight=getattr(old_model, 'class_weight', None),
    random_state=getattr(old_model, 'random_state', 42),
    solver=getattr(old_model, 'solver', 'lbfgs'),
    max_iter=getattr(old_model, 'max_iter', 1000),
    warm_start=getattr(old_model, 'warm_start', False),
    n_jobs=getattr(old_model, 'n_jobs', None),
)

# ── Step 3: transplant fitted attributes ───────────────────────────────────
fitted_attrs = ['coef_', 'intercept_', 'classes_', 'n_iter_',
                'n_features_in_', 'feature_names_in_']

for attr in fitted_attrs:
    val = getattr(old_model, attr, None)
    if val is not None:
        setattr(new_model, attr, val)
        print(f"  Copied {attr}: {np.shape(val)}")

# ── Step 4: verify predict_proba works ─────────────────────────────────────
n_features = new_model.coef_.shape[1]
dummy = np.zeros((1, n_features))
proba = new_model.predict_proba(dummy)
print(f"\npredict_proba smoke-test passed: {proba}")

# ── Step 5: overwrite the pickle ───────────────────────────────────────────
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(new_model, f)

print(f"\n✓ Repaired model saved to: {MODEL_PATH}")
print("Restart Flask now.")

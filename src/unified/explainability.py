"""
Unified Explainable AI (XAI), Uncertainty Quantification, and Reliability Profiling
for both EPIStress stress classifiers and the Mendeley GAD-7 anxiety classifier.

Implements pure-NumPy/scikit-learn exact attribution methods (zero external SHAP dependency):
1. Linear Log-Odds Attribution (w_j * z_j) for Logistic Regression.
2. Exact Tree-Path / Saabas Contribution Decomposition for Random Forest classifiers
   (guaranteed local additivity: base_value + sum_j phi_j == predicted class-1 probability).
3. Separate Uncertainty & Reliability Profiling:
   - Epistemic ensemble disagreement (std of individual tree probability votes)
   - Predictive Shannon entropy H(p)
   - Decision boundary margin |p - 0.5| * 2
   - Temporal stability across recording epochs (std & IQR)
   - Signal Quality Index (SQI) health summary
   - Honest reliability tier anchored to verified LOSO / GroupKFold benchmarks
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.unified.schema import MODEL_REGISTRY_INFO


def _extract_class1_tree_values(tree, n_classes: int = 2) -> np.ndarray:
    """
    Extract normalized P(class=1) at every node of a fitted sklearn DecisionTreeClassifier.
    Compatible across scikit-learn versions where tree.value stores proportions or counts.
    """
    raw_values = tree.value[:, 0, :]  # shape (node_count, n_classes)
    totals = np.sum(raw_values, axis=1, keepdims=True)
    safe_totals = np.where(totals > 0.0, totals, 1.0)
    probs = raw_values / safe_totals
    if probs.shape[1] >= 2:
        return probs[:, 1]
    return probs[:, 0]


def compute_rf_treepath_attributions(
    rf_model: Any,
    X_scaled: np.ndarray,
    feature_names: List[str],
    top_k: int = 12,
    raw_feature_values: Optional[np.ndarray] = None,
    baseline_reference: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Exact Saabas / Tree-Path contribution decomposition for a fitted RandomForestClassifier.
    For each epoch i and each tree t, walks the active root-to-leaf decision path and assigns
    every split's probability shift (child_prob - parent_prob) to that split's feature.
    Averaged across all trees, the contributions strictly satisfy:
        mean_base_value + sum_j(contrib[i, j]) == rf_model.predict_proba(X_scaled)[i, 1]
    """
    X_arr = np.asarray(X_scaled, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)
    n_samples, n_features = X_arr.shape

    estimators = rf_model.estimators_
    n_trees = len(estimators)
    contributions = np.zeros((n_samples, n_features), dtype=np.float64)
    tree_preds_all = np.zeros((n_trees, n_samples), dtype=np.float64)
    base_values = np.zeros(n_trees, dtype=np.float64)

    for t_idx, est in enumerate(estimators):
        tree = est.tree_
        node_probs = _extract_class1_tree_values(tree)
        base_values[t_idx] = node_probs[0]

        children_left = tree.children_left
        children_right = tree.children_right
        split_feature = tree.feature

        node_indicator = est.decision_path(X_arr)
        indptr = node_indicator.indptr
        indices = node_indicator.indices

        for i in range(n_samples):
            path_nodes = indices[indptr[i]:indptr[i + 1]]
            tree_preds_all[t_idx, i] = node_probs[path_nodes[-1]]
            for step in range(len(path_nodes) - 1):
                parent = path_nodes[step]
                child = path_nodes[step + 1]
                feat_idx = split_feature[parent]
                if feat_idx >= 0:
                    contributions[i, feat_idx] += (node_probs[child] - node_probs[parent])

    contributions /= float(n_trees)
    mean_base_value = float(np.mean(base_values))
    mean_tree_probs = np.mean(tree_preds_all, axis=0)
    std_tree_probs = np.std(tree_preds_all, axis=0)

    # Check exact local additivity
    reconstructed = mean_base_value + np.sum(contributions, axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed - mean_tree_probs)))

    # Aggregate recording-level signed & absolute importance
    mean_signed = np.mean(contributions, axis=0)
    mean_abs = np.mean(np.abs(contributions), axis=0)
    gini_imp = getattr(rf_model, "feature_importances_", np.zeros(n_features))

    order = np.argsort(mean_abs)[::-1][:top_k]
    rows = []
    for idx in order:
        fname = feature_names[idx]
        s_val = float(mean_signed[idx])
        a_val = float(mean_abs[idx])
        row: Dict[str, Any] = {
            "feature": fname,
            "mean_signed_attribution": round(s_val, 5),
            "mean_abs_attribution": round(a_val, 5),
            "direction": "Positive Class (+)" if s_val >= 0 else "Negative Class (-)",
            "global_gini_importance": round(float(gini_imp[idx]), 5),
            "mean_scaled_z": round(float(np.mean(X_arr[:, idx])), 4),
        }
        if raw_feature_values is not None:
            row["raw_mean"] = round(float(np.mean(raw_feature_values[:, idx])), 4)
        if baseline_reference is not None and fname in baseline_reference:
            row["baseline_median"] = round(float(baseline_reference[fname]), 4)
        rows.append(row)

    return {
        "method": "Exact Random Forest Tree-Path Decomposition (Saabas)",
        "base_value": round(mean_base_value, 5),
        "contributions_matrix": contributions,
        "tree_probabilities": tree_preds_all,
        "mean_tree_probabilities": mean_tree_probs,
        "epistemic_std_per_epoch": std_tree_probs,
        "max_additivity_error": max_additivity_err,
        "top_attributions_df": pd.DataFrame(rows),
    }


def compute_lr_logodds_attributions(
    lr_model: Any,
    X_scaled: np.ndarray,
    feature_names: List[str],
    top_k: int = 12,
    raw_feature_values: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Exact additive log-odds contribution decomposition for Logistic Regression:
        logit(p_i) = intercept + sum_j (w_j * z_ij)
    """
    X_arr = np.asarray(X_scaled, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    coefs = lr_model.coef_[0]
    intercept = float(lr_model.intercept_[0])
    contributions = X_arr * coefs  # shape (n_samples, n_features)
    logits = intercept + np.sum(contributions, axis=1)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    # Note: linear model lacks tree disagreement; report analytical boundary-sensitivity proxy
    # via sigmoid derivative p*(1-p) scaled to [0, 0.5]
    mean_signed = np.mean(contributions, axis=0)
    mean_abs = np.mean(np.abs(contributions), axis=0)

    order = np.argsort(mean_abs)[::-1][:top_k]
    rows = []
    for idx in order:
        fname = feature_names[idx]
        s_val = float(mean_signed[idx])
        a_val = float(mean_abs[idx])
        row: Dict[str, Any] = {
            "feature": fname,
            "mean_signed_attribution": round(s_val, 5),
            "mean_abs_attribution": round(a_val, 5),
            "direction": "Positive Class (+)" if s_val >= 0 else "Negative Class (-)",
            "model_coef_w": round(float(coefs[idx]), 5),
            "mean_scaled_z": round(float(np.mean(X_arr[:, idx])), 4),
        }
        if raw_feature_values is not None:
            row["raw_mean"] = round(float(np.mean(raw_feature_values[:, idx])), 4)
        rows.append(row)

    # Check exact logit additivity against sklearn predict_proba
    sklearn_probs = lr_model.predict_proba(X_arr)[:, 1]
    max_additivity_err = float(np.max(np.abs(probs - sklearn_probs)))

    return {
        "method": "Exact Linear Log-Odds Attribution (w_j * z_j)",
        "base_value": round(intercept, 5),
        "contributions_matrix": contributions,
        "tree_probabilities": None,
        "mean_tree_probabilities": probs,
        "epistemic_std_per_epoch": None,
        "max_additivity_error": max_additivity_err,
        "top_attributions_df": pd.DataFrame(rows),
    }


def compute_uncertainty_profile(
    probabilities: np.ndarray,
    epistemic_std_per_epoch: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Quantify prediction uncertainty across a recording's epochs.
    Clearly separates predictive entropy, decision margin, temporal volatility,
    and ensemble tree disagreement (epistemic uncertainty proxy).
    """
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))  # max 1.0 at p=0.5
    margin = np.abs(p - 0.5) * 2.0  # 0 at boundary, 1 at extreme

    q25, q75 = np.percentile(p, [25, 75]) if len(p) >= 2 else (float(p[0]), float(p[0]))
    temporal_std = float(np.std(p)) if len(p) >= 2 else 0.0
    temporal_iqr = float(q75 - q25)

    # Fraction of borderline epochs near the 0.5 threshold [0.40, 0.60]
    borderline_pct = float(np.mean((p >= 0.40) & (p <= 0.60)) * 100.0)

    profile: Dict[str, Any] = {
        "n_epochs": int(len(p)),
        "mean_probability": round(float(np.mean(p)), 4),
        "median_probability": round(float(np.median(p)), 4),
        "min_probability": round(float(np.min(p)), 4),
        "max_probability": round(float(np.max(p)), 4),
        "temporal_std": round(temporal_std, 4),
        "temporal_iqr": round(temporal_iqr, 4),
        "mean_predictive_entropy_bits": round(float(np.mean(entropy)), 4),
        "max_predictive_entropy_bits": round(float(np.max(entropy)), 4),
        "mean_decision_margin": round(float(np.mean(margin)), 4),
        "borderline_epoch_pct": round(borderline_pct, 1),
        "per_epoch_entropy": np.round(entropy, 4).tolist(),
        "per_epoch_margin": np.round(margin, 4).tolist(),
    }

    if epistemic_std_per_epoch is not None:
        ep = np.asarray(epistemic_std_per_epoch, dtype=np.float64)
        profile["mean_ensemble_disagreement_std"] = round(float(np.mean(ep)), 4)
        profile["max_ensemble_disagreement_std"] = round(float(np.max(ep)), 4)
        profile["per_epoch_epistemic_std"] = np.round(ep, 4).tolist()
        profile["uncertainty_type"] = "Ensemble Tree Disagreement (Epistemic Proxy) + Predictive Entropy"
    else:
        profile["mean_ensemble_disagreement_std"] = None
        profile["max_ensemble_disagreement_std"] = None
        profile["per_epoch_epistemic_std"] = None
        profile["uncertainty_type"] = "Predictive Entropy & Linear Margin (Single Deterministic Model)"

    return profile


def compute_sqi_reliability(sqi_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Summarize channel-level Signal Quality Index (SQI) dictionary into a normalized [0, 1] score.
    Handles both single-recording dicts ({ch: sqi}) and dual-recording dicts ({'task': ..., 'baseline': ...}).
    """
    def _summarize_single(ch_dict: Dict[str, Any]) -> Tuple[int, int, List[str]]:
        total = len(ch_dict)
        valid = 0
        flagged = []
        for ch, info in ch_dict.items():
            if isinstance(info, dict):
                if info.get("is_valid", False):
                    valid += 1
                else:
                    flagged.append(f"{ch} ({info.get('reason', 'quality warning')})")
        return valid, total, flagged

    if "task" in sqi_report and "baseline" in sqi_report and isinstance(sqi_report["task"], dict):
        tv, tt, tf = _summarize_single(sqi_report["task"])
        bv, bt, bf = _summarize_single(sqi_report["baseline"])
        total = tt + bt
        valid = tv + bv
        flagged = [f"Task: {x}" for x in tf] + [f"Baseline: {x}" for x in bf]
        scope = "dual_recording"
    else:
        valid, total, flagged = _summarize_single(sqi_report)
        scope = "single_recording"

    ratio = float(valid / total) if total > 0 else 0.0
    return {
        "scope": scope,
        "valid_channels": valid,
        "total_channels": total,
        "sqi_score": round(ratio, 3),
        "flagged_channels": flagged,
        "quality_status": "Good" if ratio >= 0.99 else ("Acceptable (Warnings)" if ratio >= 0.75 else "Degraded"),
    }


def build_model_reliability_tier(
    model_key: str,
    uncertainty: Dict[str, Any],
    sqi_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Synthesize an honest, non-inflated reliability profile combining:
    1. Out-of-sample validated CV balanced accuracy (never overclaims beyond benchmark).
    2. Signal quality ratio on the current recording.
    3. Predictive entropy / borderline epoch fraction.
    4. Population applicability boundary (epilepsy vs. non-epilepsy).
    """
    info = MODEL_REGISTRY_INFO.get(model_key, {})
    cv_acc = info.get("balanced_acc_mean", 0.5)
    cv_std = info.get("balanced_acc_std", 0.1)
    mean_ent = uncertainty.get("mean_predictive_entropy_bits", 1.0)
    sqi_ratio = sqi_summary.get("sqi_score", 0.0)
    borderline = uncertainty.get("borderline_epoch_pct", 100.0)

    # Honest reliability label anchored to genuine CV generalization ceiling
    if model_key == "anxiety_screening":
        tier = "Low / Exploratory Only"
        rationale = (
            f"Trained on N=38 non-epilepsy students (5-fold GroupKFold bal. acc: "
            f"{cv_acc*100:.2f}% ± {cv_std*100:.2f}%, barely above 50% chance). "
            "NOT validated for epilepsy patients."
        )
    elif model_key == "spectral_calibrated":
        if sqi_ratio >= 0.75 and mean_ent < 0.96:
            tier = "Moderate (Research Benchmark)"
        else:
            tier = "Moderate-Low (Check Signal/Entropy)"
        rationale = (
            f"Strongest validated candidate in epilepsy cohort "
            f"({cv_acc*100:.2f}% ± {cv_std*100:.2f}% strict temporal LOSO, N=18). "
            f"Current recording SQI={sqi_ratio*100:.0f}%, entropy={mean_ent:.3f} bits, "
            f"borderline epochs={borderline:.1f}%."
        )
    elif model_key == "baseline_calibrated":
        if sqi_ratio >= 0.75 and mean_ent < 0.96:
            tier = "Moderate (Research Benchmark)"
        else:
            tier = "Moderate-Low (Check Signal/Entropy)"
        rationale = (
            f"Audited baseline-calibrated RF ({cv_acc*100:.2f}% ± {cv_std*100:.2f}% strict temporal LOSO, N=18). "
            f"Current recording SQI={sqi_ratio*100:.0f}%, entropy={mean_ent:.3f} bits."
        )
    else:
        tier = "Low-Moderate (Uncalibrated Baseline)"
        rationale = (
            f"Uncalibrated task-only LR ({cv_acc*100:.2f}% ± {cv_std*100:.2f}% LOSO, N=18). "
            f"High inter-subject impedance variance without resting calibration. "
            f"Current SQI={sqi_ratio*100:.0f}%, entropy={mean_ent:.3f} bits."
        )

    return {
        "model_key": model_key,
        "display_name": info.get("display_name", model_key),
        "reliability_tier": tier,
        "validated_cv_bal_acc_pct": round(cv_acc * 100.0, 2),
        "validated_cv_std_pct": round(cv_std * 100.0, 2),
        "sqi_score": sqi_ratio,
        "mean_entropy_bits": mean_ent,
        "epilepsy_cohort_validated": info.get("epilepsy_validated", False),
        "clinical_diagnostic_validated": False,
        "rationale": rationale,
        "caution_note": (
            "Model probability is an uncalibrated decision score, NOT clinical diagnostic confidence."
        ),
    }

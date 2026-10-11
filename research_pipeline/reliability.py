"""Validation-only rule fitting and patient-weighted transportability summaries."""
from collections import Counter, defaultdict
import numpy as np
from confidence import SCORE_METHODS, operational_failure


def patient_weights(rows):
    counts = Counter(str(row["patient_id"]) for row in rows)
    return np.asarray([1.0/counts[str(row["patient_id"])] for row in rows])


def _vectors(scores, labels, weights=None):
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)
    if scores.ndim != 1 or scores.shape != labels.shape or scores.shape != weights.shape:
        raise ValueError("Scores, labels and weights must be equal length vectors")
    if not np.isfinite(scores).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Finite scores and positive finite weights required")
    return scores, labels, weights


def _blocks(scores):
    starts = np.r_[0, np.flatnonzero(np.diff(scores) != 0)+1]
    return zip(starts, np.r_[starts[1:], len(scores)]) if len(scores) else []


def weighted_auc(scores, labels, weights=None):
    scores, labels, weights = _vectors(scores, labels, weights)
    positive, negative = weights[labels].sum(), weights[~labels].sum()
    if not positive or not negative:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    scores, labels, weights = scores[order], labels[order], weights[order]
    starts = np.r_[0, np.flatnonzero(np.diff(scores) != 0)+1]
    block_positive = np.add.reduceat(weights*labels, starts)
    block_negative = np.add.reduceat(weights*~labels, starts)
    prior_negative = np.cumsum(block_negative)-block_negative
    numerator = np.dot(block_positive, prior_negative+.5*block_negative)
    return float(numerator/(positive*negative))


def weighted_ap(scores, labels, weights=None):
    scores, labels, weights = _vectors(scores, labels, weights)
    positive = weights[labels].sum()
    if not positive or not weights[~labels].sum():
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    scores, labels, weights = scores[order], labels[order], weights[order]
    starts = np.r_[0, np.flatnonzero(np.diff(scores) != 0)+1]
    added_tp = np.add.reduceat(weights*labels, starts)
    tp, seen = np.cumsum(added_tp), np.cumsum(np.add.reduceat(weights, starts))
    ap = np.sum(added_tp/positive*tp/seen)
    return float(ap)


def weighted_quantile(values, quantiles, weights=None):
    values = np.asarray(values, dtype=float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    if values.ndim != 1 or values.shape != weights.shape or not len(values):
        raise ValueError("Nonempty values and matching weights required")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Finite values and positive finite weights required")
    quantiles = np.asarray(quantiles, dtype=float)
    if not np.isfinite(quantiles).all() or (quantiles < 0).any() or (quantiles > 1).any():
        raise ValueError("Quantiles must be in [0,1]")
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[order])/weights.sum()
    indices = np.minimum(np.searchsorted(cdf, quantiles, side="left"), len(values)-1)
    return values[order][indices]


def weighted_risk_curve(confidence, risk, weights=None):
    confidence, risk = np.asarray(confidence, dtype=float), np.asarray(risk, dtype=float)
    weights = np.ones(len(confidence)) if weights is None else np.asarray(weights, dtype=float)
    if confidence.ndim != 1 or confidence.shape != risk.shape or confidence.shape != weights.shape:
        raise ValueError("Confidence, risk and weights must have matching shapes")
    if not np.isfinite(confidence).all() or not np.isfinite(risk).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Risk curve inputs must be finite, weights positive")
    if not len(confidence):
        return []
    order = np.argsort(-confidence, kind="stable")
    confidence, risk, weights = confidence[order], risk[order], weights[order]
    starts = np.r_[0, np.flatnonzero(np.diff(confidence) != 0)+1]
    ends = np.r_[starts[1:], len(confidence)]
    seen = np.cumsum(weights)[ends-1]
    current_risk = np.cumsum(weights*risk)[ends-1]/seen
    coverage = seen/weights.sum()
    aurc = np.cumsum(np.diff(np.r_[0., coverage])*current_risk)
    return [{"confidence_threshold": float(confidence[start]), "coverage": float(c),
             "risk": float(r), "retained_cases": int(end), "aurc": float(a)}
            for start, end, c, r, a in zip(starts, ends, coverage, current_risk, aurc)]


def _groups(rows, fields=("region",)):
    result = defaultdict(list)
    for row in rows:
        result[tuple(str(row[field]) for field in fields)].append(row)
    return result


def fit_rules(rows):
    """Call only with frozen validation predictions; never accepts a test split."""
    rows = list(rows)
    if not rows:
        raise ValueError("Validation rows are required")
    if any(row.get("assigned_split", row.get("split")) != "validation"
           or ("split" in row and row["split"] != "validation") for row in rows):
        raise ValueError("Rules may only be fitted on validation")
    if len(set(str(row.get("model_id", "unspecified")) for row in rows)) != 1:
        raise ValueError("Fit one model's validation predictions at a time")
    result = {}
    for (region,), group in _groups(rows).items():
        weights = patient_weights(group)
        failures = np.asarray([operational_failure(row["gt_present"], row["dice"], row["pred_volume_ml"]) for row in group])
        two_classes = failures.any() and not failures.all()
        comparisons, selected, best = {}, SCORE_METHODS[0], -np.inf
        for method in SCORE_METHODS:
            confidence = np.asarray([row[method] for row in group], dtype=float)
            if not np.isfinite(confidence).all():
                raise ValueError("All validation methods require finite scores: "+method)
            ap = weighted_ap(1-confidence, failures, weights)
            comparisons[method] = {"auroc": weighted_auc(1-confidence, failures, weights), "auprc": ap}
            if two_classes and ap > best + 1e-12:
                selected, best = method, ap
        q20, q80 = weighted_quantile([row[selected] for row in group], [.2, .8], weights)
        positive = [row for row in group if row["gt_present"]]
        tertiles = weighted_quantile([row["gt_volume_ml"] for row in positive], [1/3, 2/3], patient_weights(positive)).tolist() if positive else None
        result[region] = {"score_method": selected, "retention_threshold": float(q20),
                          "confidence_threshold": float(q80), "gt_volume_tertiles": tertiles,
                          "dice_failure_threshold": .5, "absent_volume_failure_threshold_ml": .1,
                          "selection_status": "selected" if two_classes else "one_class_fallback",
                          "validation_cases": len(group), "validation_patients": len(set(row["patient_id"] for row in group)),
                          "comparison": comparisons}
    return result


def apply_rules(rows, frozen_regions):
    result = []
    for source in rows:
        row = dict(source)
        rules = frozen_regions[str(row["region"])]
        method = rules["score_method"]
        confidence = float(row[method])
        if not np.isfinite(confidence):
            raise ValueError("Selected confidence must be finite")
        failure = operational_failure(row["gt_present"], row["dice"], row["pred_volume_ml"],
                                      rules["dice_failure_threshold"], rules["absent_volume_failure_threshold_ml"])
        row.update(score_method=method, confidence=confidence, entropy=1-confidence if "entropy" in method else float("nan"),
                   failure=int(failure), confident_failure=int(failure and confidence >= rules["confidence_threshold"]),
                   retained=int(confidence >= rules["retention_threshold"]))
        if not row["gt_present"]:
            row["size_category"] = "gt_absent"
        elif rules["gt_volume_tertiles"] is None:
            row["size_category"] = "unavailable"
        else:
            lower, upper = rules["gt_volume_tertiles"]
            row["size_category"] = "small" if row["gt_volume_ml"] <= lower else "medium" if row["gt_volume_ml"] <= upper else "large"
        result.append(row)
    return result


def _interval(estimate, replicates):
    replicates = np.asarray(replicates, dtype=float)
    finite = replicates[np.isfinite(replicates)]
    low, high = np.quantile(finite, [.025, .975]) if len(finite) else [float("nan")]*2
    return {"estimate": float(estimate), "ci_low": float(low), "ci_high": float(high),
            "valid_bootstrap_replicates": len(finite)}


def _patient_draws(group, bootstrap, rng):
    patients = sorted(set(str(row["patient_id"]) for row in group))
    lookup = {patient: index for index, patient in enumerate(patients)}
    indices = np.asarray([lookup[str(row["patient_id"])] for row in group])
    draws = rng.integers(0, len(patients), size=(bootstrap, len(patients)))
    return patients, indices, draws


def _mean_and_ci(group, field, condition, patients, draws):
    values = defaultdict(list)
    for row in group:
        value = float(row.get(field, float("nan")))
        if condition(row) and np.isfinite(value):
            values[str(row["patient_id"])].append(value)
    patient_means = np.asarray([np.mean(values[patient]) if values[patient] else float("nan") for patient in patients])
    finite = patient_means[np.isfinite(patient_means)]
    if not len(finite):
        result = _interval(float("nan"), [])
    else:
        sampled = patient_means[draws]
        denominators = np.isfinite(sampled).sum(axis=1)
        sums = np.nansum(sampled, axis=1)
        replicates = np.divide(sums, denominators, out=np.full(len(sums), np.nan), where=denominators > 0)
        result = _interval(finite.mean(), replicates)
    result.update(patients=len(finite), cases=sum(map(len, values.values())))
    return result


def _evaluation_groups(rows):
    normalized = [dict(row, model_id=str(row.get("model_id", "unspecified"))) for row in rows]
    for (cohort, region, model), group in sorted(_groups(normalized, ("cohort", "region", "model_id")).items()):
        yield cohort, region, model, "all", group
        for category in sorted({str(row.get("size_category", "")) for row in group}-{ "" }):
            yield cohort, region, model, "size:"+category, [row for row in group if str(row.get("size_category", "")) == category]
        if "additional" in cohort.lower():
            sites = sorted(set(str(row.get("site", "")) for row in group)-{""})
            for site in sites:
                yield cohort, region, model, "site:"+site, [row for row in group if str(row.get("site", "")) == site]


def _metric_definitions(group):
    always = lambda row: True
    positive = lambda row: bool(row["gt_present"])
    definitions = {
        "dice_gt_present": ("dice", positive),
        "dice_nnunet_empty_convention": ("dice", always),
        "false_positive_gt_absent": ("gt_absent_prediction_present", lambda row: not row["gt_present"]),
        "failure": ("failure", always),
    }
    fields = {
        "hd95_defined": "hd95", "sensitivity_gt_present": "sensitivity",
        "precision_defined": "precision", "relative_volume_error_gt_present": "volume_error",
        "absolute_volume_error_ml": "volume_error_ml", "signed_volume_error_ml": "signed_volume_error_ml",
        "gt_volume_ml": "gt_volume_ml", "pred_volume_ml": "pred_volume_ml",
        "fp_volume_ml": "fp_volume_ml", "fn_volume_ml": "fn_volume_ml",
        "component_matched_dice": "component_matched_dice", "lesion_detection_rate": "lesion_detection_rate",
        "lesion_precision": "lesion_precision", "reference_components": "reference_components",
        "prediction_components": "prediction_components", "matched_components": "matched_components",
        "fn_components": "fn_components", "fp_components": "fp_components",
        "rc_to_netc_fraction": "rc_to_netc_fraction", "netc_to_rc_fraction": "netc_to_rc_fraction",
    }
    for name, field in fields.items():
        if any(field in row for row in group):
            condition = positive if name in ("sensitivity_gt_present", "relative_volume_error_gt_present", "lesion_detection_rate") else always
            definitions[name] = (field, condition)
    for error in ("prediction_empty_miss", "no_overlap", "gt_absent_prediction_present", "low_dice", "rc_netc_confusion"):
        definitions[error+"_all"] = (error, always)
        if error != "gt_absent_prediction_present":
            definitions[error+"_gt_present"] = (error, positive)
    for dice_threshold in (.3, .5, .7):
        for fp_threshold in (0, .1, .5):
            field = f"failure_dice_{dice_threshold:g}_fp_ml_{fp_threshold:g}"
            definitions[field] = (field, always)
    for domain in ("union", "candidate"):
        for metric in ("ece", "brier", "nll"):
            field = f"calibration_{domain}_{metric}"
            if any(field in row for row in group):
                definitions[f"per_case_calibration_{domain}_{metric}"] = (field, always)
    if any("confidence" in row for row in group):
        definitions.update({
            "confident_failure_all": ("confident_failure", always),
            "confident_failure_among_failure": ("confident_failure", lambda row: bool(row["failure"])),
            "fixed_threshold_retention": ("retained", always),
            "fixed_threshold_risk": ("failure", lambda row: bool(row["retained"])),
        })
    return definitions


def _prepared_rows(group):
    result = []
    for source in group:
        row = dict(source)
        row.setdefault("failure", int(operational_failure(row["gt_present"], row["dice"], row["pred_volume_ml"])))
        row["gt_absent_prediction_present"] = int(not row["gt_present"] and row["pred_volume_ml"] > 0)
        flags = set(str(row.get("error_type", "")).split(";"))
        row.setdefault("prediction_empty_miss", int(row["gt_present"] and row["pred_volume_ml"] == 0))
        row.setdefault("no_overlap", int(row["gt_present"] and row["dice"] == 0))
        row.setdefault("low_dice", int(row["gt_present"] and row["dice"] < .5))
        row.setdefault("rc_netc_confusion", int("rc_netc_confusion" in flags))
        for dice_threshold in (.3, .5, .7):
            for fp_threshold in (0, .1, .5):
                row[f"failure_dice_{dice_threshold:g}_fp_ml_{fp_threshold:g}"] = int(operational_failure(
                    row["gt_present"], row["dice"], row["pred_volume_ml"], dice_threshold, fp_threshold))
        result.append(row)
    return result


def _aurc(confidence, risk, weights):
    if not len(confidence):
        return float("nan")
    order = np.argsort(-confidence, kind="stable")
    confidence, risk, weights = confidence[order], risk[order], weights[order]
    ends = np.r_[np.flatnonzero(np.diff(confidence) != 0)+1, len(confidence)]
    seen = np.cumsum(weights)[ends-1]
    risks = np.cumsum(weights*risk)[ends-1]/seen
    coverage = seen/weights.sum()
    return float(np.sum(np.diff(np.r_[0., coverage])*risks))


def _detection_intervals(group, patient_indices, draws):
    confidence = np.asarray([row["confidence"] for row in group], dtype=float)
    failure = np.asarray([row["failure"] for row in group], dtype=bool)
    positive = np.asarray([bool(row["gt_present"]) for row in group])
    quality_risk = 1-np.asarray([row["dice"] for row in group], dtype=float)
    weights = patient_weights(group)
    positive_weights = patient_weights([row for row in group if row["gt_present"]])
    definitions = {
        "auroc": lambda selected, w: weighted_auc(1-confidence[selected], failure[selected], w),
        "auprc": lambda selected, w: weighted_ap(1-confidence[selected], failure[selected], w),
        "binary_aurc": lambda selected, w: _aurc(confidence[selected], failure[selected].astype(float), w),
    }
    results = {name: function(np.ones(len(group), dtype=bool), weights) for name, function in definitions.items()}
    results["continuous_aurc"] = _aurc(confidence[positive], quality_risk[positive], positive_weights)
    replicates = {name: [] for name in results}
    for draw in draws:
        multiplicity = np.bincount(draw, minlength=len(set(patient_indices)))
        case_multiplicity = multiplicity[patient_indices]
        selected = case_multiplicity > 0
        bootstrap_weights = weights[selected]*case_multiplicity[selected]
        for name, function in definitions.items():
            replicates[name].append(function(selected, bootstrap_weights))
        selected_positive = case_multiplicity[positive] > 0
        replicates["continuous_aurc"].append(_aurc(
            confidence[positive][selected_positive], quality_risk[positive][selected_positive],
            positive_weights[selected_positive]*case_multiplicity[positive][selected_positive]))
    return {name: _interval(value, replicates[name]) for name, value in results.items()}


def summarize_metrics(rows, bootstrap=2000, seed=20261003):
    """Patient means with cluster bootstrap; works without probabilities/confidence."""
    if bootstrap < 0:
        raise ValueError("Bootstrap count must be nonnegative")
    rng, result = np.random.default_rng(seed), []
    for cohort, region, model, subgroup, source in _evaluation_groups(rows):
        group = _prepared_rows(source)
        patients, patient_indices, draws = _patient_draws(group, bootstrap, rng)
        summary = {"cohort": cohort, "region": region, "model_id": model, "subgroup": subgroup,
                   "cases": len(group), "patients": len(patients), "bootstrap_replicates": bootstrap,
                   "calibration_aggregation": "patient mean of within-patient per-case conditional-domain metrics; not pooled voxel ECE"}
        for name, (field, condition) in _metric_definitions(group).items():
            summary[name] = _mean_and_ci(group, field, condition, patients, draws)
        summary["hd95_status_counts"] = dict(Counter(str(row.get("hd95_status", "unknown")) for row in group))
        if all("confidence" in row for row in group):
            intervals = _detection_intervals(group, patient_indices, draws)
            for name, interval in intervals.items():
                summary[name], summary[name+"_ci"] = interval["estimate"], interval
            summary["failure_prevalence"] = float(np.average([row["failure"] for row in group], weights=patient_weights(group)))
        result.append(summary)
    return result


def summarize_rows(rows, bootstrap=2000, seed=20261003):
    return summarize_metrics(rows, bootstrap, seed)


def risk_curves(rows):
    result = []
    for cohort, region, model, subgroup, group in _evaluation_groups(rows):
        if subgroup.startswith("size:"):
            continue
        for definition, subset in (("binary_failure_all", group), ("one_minus_dice_gt_present", [row for row in group if row["gt_present"]])):
            if not subset:
                continue
            risk = [row["failure"] if definition == "binary_failure_all" else 1-row["dice"] for row in subset]
            curve = weighted_risk_curve([row["confidence"] for row in subset], risk, patient_weights(subset))
            for point in curve:
                result.append(dict(point, cohort=cohort, region=region, model_id=model, subgroup=subgroup,
                                   risk_definition=definition, final_aurc=curve[-1]["aurc"]))
    return result

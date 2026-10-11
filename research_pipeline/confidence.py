"""GT-free region confidence and explicitly conditional calibration metrics."""
import numpy as np

SCORE_METHODS = (
    "candidate_binary_entropy", "top_binary_entropy",
    "top_multiclass_entropy", "pairwise_dice",
)
CHUNK_SIZE = 262144


def entropy(prob, axis=0, eps=1e-8):
    p = np.asarray(prob, dtype=float)
    return -np.sum(p * np.log(np.clip(p, eps, 1.0)), axis=axis)


def ensemble_disagreement(probabilities):
    p = np.asarray(probabilities)
    if p.ndim != 5:
        raise ValueError("Expected [seed, class, x, y, z] probabilities")
    return np.mean(np.var(p, axis=0), axis=0)


def pairwise_dice(masks):
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    if masks and any(mask.shape != masks[0].shape for mask in masks):
        raise ValueError("Pairwise masks must have identical shapes")
    values = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            denominator = int(masks[i].sum()) + int(masks[j].sum())
            values.append(2.0 * np.count_nonzero(masks[i] & masks[j]) / denominator
                          if denominator else 1.0)
    return float(np.mean(values)) if values else float("nan")


def case_confidence(prob):
    """Legacy global confidence; not used for primary region scoring."""
    return float(np.max(np.asarray(prob), axis=0).mean())


def confident_failure(confidence, quality, confidence_threshold, failure_threshold):
    return int(np.isfinite(confidence) and np.isfinite(quality)
               and confidence >= confidence_threshold and quality < failure_threshold)


def operational_failure(gt_present, dice, pred_volume_ml, dice_threshold=.5,
                        absent_volume_threshold=.1):
    if gt_present:
        if not np.isfinite(dice):
            raise ValueError("GT-present Dice must be finite")
        return bool(dice < dice_threshold)
    if not np.isfinite(pred_volume_ml) or pred_volume_ml < 0:
        raise ValueError("Prediction volume must be finite and nonnegative")
    return bool(pred_volume_ml > 0 if absent_volume_threshold == 0
                else pred_volume_ml >= absent_volume_threshold)


def _binary_entropy(p):
    p = np.asarray(p, dtype=float)
    return -(p * np.log(np.clip(p, 1e-12, 1))
             + (1-p) * np.log(np.clip(1-p, 1e-12, 1))) / np.log(2)


def _top_indices(values, number):
    """Bounded temporary memory, probability ties resolved by flat index."""
    values = np.asarray(values).reshape(-1)
    number = min(number, len(values))
    selected = np.empty(0, dtype=np.int64)
    for start in range(0, len(values), CHUNK_SIZE):
        candidates = np.concatenate((selected, np.arange(start, min(start+CHUNK_SIZE, len(values)))))
        scores = values[candidates]
        if len(candidates) > number:
            cutoff = np.partition(scores, len(scores)-number)[len(scores)-number]
            higher = candidates[scores > cutoff]
            tied = np.sort(candidates[scores == cutoff])[:number-len(higher)]
            selected = np.concatenate((higher, tied))
        else:
            selected = candidates
    return selected[np.lexsort((selected, -values[selected]))]


def region_confidence(prob, voxel_volume_ml, seed_masks):
    """Input probabilities use original NIfTI axes and channels [BG,1,2,3,4]."""
    p = np.asarray(prob)
    if p.ndim != 4 or p.shape[0] != 5 or any(n == 0 for n in p.shape[1:]):
        raise ValueError("Expected nonempty [5,x,y,z] probabilities")
    if not np.isfinite(voxel_volume_ml) or voxel_volume_ml <= 0:
        raise ValueError("Voxel volume must be positive")
    seeds = [np.asarray(mask) for mask in seed_masks]
    if len(seeds) != 3 or any(mask.shape != p.shape[1:] for mask in seeds):
        raise ValueError("Exactly three seed label masks matching probabilities are required")
    if any(not np.isin(mask, [0, 1, 2, 3, 4]).all() for mask in seeds):
        raise ValueError("Unknown seed-mask labels")
    flat = p.reshape(5, -1)
    for start in range(0, flat.shape[1], CHUNK_SIZE):
        chunk = flat[:, start:start+CHUNK_SIZE]
        if not np.isfinite(chunk).all() or (chunk < 0).any() or (chunk > 1).any():
            raise ValueError("Invalid probabilities")
        if not np.allclose(chunk.sum(axis=0), 1, atol=2e-3, rtol=0):
            raise ValueError("Probability channels must sum to one")
    prediction = p.argmax(axis=0)
    top_count = max(1, int(np.ceil(.1 / voxel_volume_ml)))
    result = {}
    for label in range(1, 5):
        values = flat[label]
        top = _top_indices(values, top_count)
        count, total = 0, 0.0
        for start in range(0, len(values), CHUNK_SIZE):
            chunk = values[start:start+CHUNK_SIZE]
            eligible = chunk[chunk > .05]
            count += len(eligible)
            total += float(_binary_entropy(eligible).sum())
        fallback = count == 0
        candidate_entropy = total / count if count else float(_binary_entropy(values[top]).mean())
        probabilities_top = flat[:, top]
        result[label] = {
            "candidate_binary_entropy": float(1-candidate_entropy),
            "top_binary_entropy": float(1-_binary_entropy(values[top]).mean()),
            "top_multiclass_entropy": float(1-entropy(probabilities_top, axis=0).mean()/np.log(5)),
            "pairwise_dice": pairwise_dice([mask == label for mask in seeds]),
            "candidate_domain_voxels": count if count else len(top),
            "candidate_fallback": fallback, "top_domain_voxels": len(top),
            "empty_prediction": not bool(np.any(prediction == label)),
            "seed_empty_count": sum(not bool(np.any(mask == label)) for mask in seeds),
            "score_status": "candidate_fallback" if fallback else "ok",
        }
    return result


def calibration_metrics(probability_binary, target_binary, domain, bins=20):
    """Conditional metrics; a GT-defined domain is offline evaluation only."""
    probability = np.asarray(probability_binary)
    target = np.asarray(target_binary)
    domain = np.asarray(domain)
    if probability.shape != target.shape or probability.shape != domain.shape:
        raise ValueError("Probability, target and calibration domain must match")
    if bins <= 0:
        raise ValueError("Positive bin count required")
    probability, target, domain = probability.reshape(-1), target.reshape(-1), domain.reshape(-1)
    bin_count = np.zeros(bins, dtype=np.int64)
    bin_probability, bin_target = np.zeros(bins), np.zeros(bins)
    brier, nll, count = 0.0, 0.0, 0
    for start in range(0, len(probability), CHUNK_SIZE):
        selected = domain[start:start+CHUNK_SIZE].astype(bool)
        p = probability[start:start+CHUNK_SIZE][selected].astype(float)
        y = target[start:start+CHUNK_SIZE][selected].astype(float)
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("Invalid calibration probabilities")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Calibration target must be binary")
        indices = np.minimum((p*bins).astype(int), bins-1)
        bin_count += np.bincount(indices, minlength=bins)
        bin_probability += np.bincount(indices, weights=p, minlength=bins)
        bin_target += np.bincount(indices, weights=y, minlength=bins)
        brier += float(np.square(p-y).sum())
        nll -= float((y*np.log(np.clip(p, 1e-12, 1))
                      + (1-y)*np.log(np.clip(1-p, 1e-12, 1))).sum())
        count += len(p)
    if not count:
        return {"ece": float("nan"), "brier": float("nan"), "nll": float("nan"), "count": 0}
    return {"ece": float(np.abs(bin_probability-bin_target).sum()/count),
            "brier": brier/count, "nll": nll/count, "count": count}


def rank_auc(scores, labels):
    from reliability import weighted_auc
    return weighted_auc(scores, labels)


def precision_recall_auc(scores, labels):
    from reliability import weighted_ap
    return weighted_ap(scores, labels)


def risk_coverage(scores, failures, coverages=None):
    from reliability import weighted_risk_curve
    curve = weighted_risk_curve(scores, np.asarray(failures, dtype=float))
    if coverages is None:
        return curve
    return [next(row for row in curve if row["coverage"] >= float(coverage))
            for coverage in coverages] if curve else []

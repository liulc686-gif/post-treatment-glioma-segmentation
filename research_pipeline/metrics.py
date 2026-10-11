"""GT-relative metrics; component metrics are project definitions, not BraTS metrics."""
import csv
from pathlib import Path
import nibabel as nib
import numpy as np

REGIONS = ((1, "NETC"), (2, "SNFH"), (3, "ET"), (4, "RC"))


def _masks(pred, ref):
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError("Masks must have identical 3D shapes")
    return pred, ref


def dice(pred, ref):
    pred, ref = _masks(pred, ref)
    den = int(pred.sum()) + int(ref.sum())
    return float(2 * np.logical_and(pred, ref).sum() / den) if den else float("nan")


def precision(pred, ref):
    pred, ref = _masks(pred, ref)
    return float(np.logical_and(pred, ref).sum() / pred.sum()) if pred.any() else float("nan")


def sensitivity(pred, ref):
    pred, ref = _masks(pred, ref)
    return float(np.logical_and(pred, ref).sum() / ref.sum()) if ref.any() else float("nan")


def volume_error(pred, ref):
    pred, ref = _masks(pred, ref)
    return float(abs(int(pred.sum()) - int(ref.sum())) / ref.sum()) if ref.any() else float("nan")


def fp_volume(pred, ref, spacing=(1, 1, 1)):
    """Legacy helper returns mm3, not mL; evaluate_case uses affine determinant."""
    pred, ref = _masks(pred, ref)
    return float(np.logical_and(pred, ~ref).sum() * np.prod(spacing))


def fn_volume(pred, ref, spacing=(1, 1, 1)):
    pred, ref = _masks(pred, ref)
    return float(np.logical_and(~pred, ref).sum() * np.prod(spacing))


def complete_miss(pred, ref):
    pred, ref = _masks(pred, ref)
    return int(ref.any() and not np.logical_and(pred, ref).any())


def _surface(mask):
    from scipy.ndimage import binary_erosion
    mask = np.asarray(mask, bool)
    return mask & ~binary_erosion(mask, border_value=0)


def hd95(pred, ref, spacing=(1, 1, 1), affine=None):
    """Pooled bidirectional 95th percentile of 6-connected boundary distances, mm."""
    pred, ref = _masks(pred, ref)
    if not pred.any() or not ref.any():
        return float("nan")
    if affine is None:
        from scipy.ndimage import distance_transform_edt
        spacing = np.asarray(spacing, float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("spacing must contain three positive finite mm values")
        ps, rs = _surface(pred), _surface(ref)
        distances = np.concatenate((distance_transform_edt(~rs, sampling=spacing)[ps],
                                    distance_transform_edt(~ps, sampling=spacing)[rs]))
    else:
        from scipy.spatial import cKDTree
        affine = _validate_affine(affine)
        # World coordinates also handle shear; column lengths would be incorrect.
        ps = nib.affines.apply_affine(affine, np.argwhere(_surface(pred)))
        rs = nib.affines.apply_affine(affine, np.argwhere(_surface(ref)))
        distances = np.concatenate((cKDTree(rs).query(ps)[0], cKDTree(ps).query(rs)[0]))
    return float(np.percentile(distances, 95))


def _connected_components(mask):
    from scipy.ndimage import label
    return label(np.asarray(mask, bool), structure=np.ones((3, 3, 3), bool))


def component_metrics(pred, ref, iou_threshold=0.1):
    """Maximize total IoU, then retain pairs with IoU >= threshold.

    Matched Dice averages matched scores plus one zero per unmatched GT/predicted
    component. Both-empty is undefined, consistent with regional Dice.
    """
    from scipy.optimize import linear_sum_assignment
    pred, ref = _masks(pred, ref)
    if not 0 < iou_threshold <= 1:
        raise ValueError("component IoU threshold must be in (0, 1]")
    pc, npred = _connected_components(pred)
    rc, nref = _connected_components(ref)
    hits, matched_sum = 0, 0.0
    if nref and npred:
        psize = np.bincount(pc.ravel(), minlength=npred + 1)[1:]
        rsize = np.bincount(rc.ravel(), minlength=nref + 1)[1:]
        overlap = (pc > 0) & (rc > 0)
        keys = (rc[overlap].astype(np.int64) - 1) * npred + pc[overlap] - 1
        intersections = np.bincount(keys, minlength=nref * npred).reshape(nref, npred)
        unions = rsize[:, None] + psize[None, :] - intersections
        ious = intersections / unions
        ri, pj = linear_sum_assignment(-ious)
        accepted = ious[ri, pj] >= iou_threshold
        ri, pj = ri[accepted], pj[accepted]
        hits = len(ri)
        matched_sum = float(np.sum(2 * intersections[ri, pj] / (rsize[ri] + psize[pj])))
    denominator = nref + npred - hits
    return {
        "component_matched_dice": matched_sum / denominator if denominator else float("nan"),
        "lesion_detection_rate": hits / nref if nref else float("nan"),
        "lesion_precision": hits / npred if npred else float("nan"),
        "reference_components": int(nref), "prediction_components": int(npred),
        "matched_components": int(hits), "fn_components": int(nref - hits),
        "fp_components": int(npred - hits),
    }


def lesion_detection_rate(pred, ref, iou_threshold=0.1):
    return component_metrics(pred, ref, iou_threshold)["lesion_detection_rate"]


def lesion_wise_dice(pred, ref):
    """Compatibility alias for project-defined component-matched Dice."""
    return component_metrics(pred, ref)["component_matched_dice"]


def _validate_affine(affine):
    affine = np.asarray(affine, float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Invalid affine")
    if not np.allclose(affine[3], [0, 0, 0, 1]) or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        raise ValueError("Affine must be nonsingular and homogeneous")
    return affine


def _labels(array):
    array = np.asarray(array)
    if array.ndim != 3 or not np.isfinite(array).all() or not np.isin(array, [0, 1, 2, 3, 4]).all():
        raise ValueError("Labels must be finite 3D integer values in 0..4")
    return array.astype(np.uint8, copy=False)


def confusion_matrix(pred, ref):
    """Rows are GT classes; columns are predicted classes (including background)."""
    pred, ref = _labels(pred), _labels(ref)
    if pred.shape != ref.shape:
        raise ValueError("Prediction and reference shapes differ")
    return np.bincount(ref.ravel().astype(np.int64) * 5 + pred.ravel(), minlength=25).reshape(5, 5)


def failure_label(gt_present, dice_value, pred_volume_ml, dice_threshold=0.5, fp_threshold_ml=0.1):
    """Threshold zero means any positive FP volume, never a both-empty failure."""
    if gt_present:
        if not np.isfinite(dice_value):
            raise ValueError("GT-present Dice must be finite")
        return int(dice_value < dice_threshold)
    return int(pred_volume_ml > 0 if fp_threshold_ml == 0 else pred_volume_ml >= fp_threshold_ml)


def evaluate_case(pred_path, ref_path, cohort, case_id, spacing=None, *, patient_id=None,
                  timepoint="", model_id="", seed=""):
    if not patient_id:
        raise ValueError("patient_id must come from the frozen patient manifest")
    pimg, rimg = nib.load(str(pred_path)), nib.load(str(ref_path))
    affine = _validate_affine(rimg.affine)
    _validate_affine(pimg.affine)
    if pimg.shape != rimg.shape or not np.allclose(pimg.affine, affine, atol=1e-5, rtol=0):
        raise ValueError("Prediction/reference shape or affine mismatch")
    unit, pred_unit = rimg.header.get_xyzt_units()[0], pimg.header.get_xyzt_units()[0]
    if unit not in ("mm", "unknown") or pred_unit not in ("mm", "unknown"):
        raise ValueError("Only millimeter NIfTI spatial units are supported")
    if spacing is not None and not np.allclose(spacing, np.linalg.norm(affine[:3, :3], axis=0)):
        raise ValueError("Explicit spacing disagrees with affine")
    pred, ref = _labels(np.asanyarray(pimg.dataobj)), _labels(np.asanyarray(rimg.dataobj))
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    matrix, rows = confusion_matrix(pred, ref), []
    for label, name in REGIONS:
        p, r = pred == label, ref == label
        nref, npred, tp = int(r.sum()), int(p.sum()), int(matrix[label, label])
        fp, fn, d = npred - tp, nref - tp, dice(p, r)
        present = nref > 0
        empty_miss, no_overlap = int(present and npred == 0), int(present and tp == 0)
        absent_fp = int(not present and npred > 0)
        hdstatus = "defined" if present and npred else ("both_empty" if not nref and not npred else "single_empty")
        low = int(present and d < 0.5)
        confusion = int((label == 1 and matrix[1, 4] > 0) or (label == 4 and matrix[4, 1] > 0))
        flags = (("prediction_empty_miss", empty_miss), ("no_overlap", no_overlap),
                 ("gt_absent_prediction_present", absent_fp), ("low_dice", low),
                 ("rc_netc_confusion", confusion))
        row = {
            "case_id": case_id, "patient_id": patient_id, "timepoint": timepoint,
            "cohort": cohort, "region": name, "label": label, "model_id": model_id, "seed": seed,
            "dice": d, "hd95": hd95(p, r, affine=affine), "hd95_status": hdstatus,
            "sensitivity": sensitivity(p, r), "precision": precision(p, r),
            "volume_error": volume_error(p, r), "volume_error_ml": abs(npred - nref) * voxel_ml,
            "signed_volume_error_ml": (npred - nref) * voxel_ml,
            "gt_volume_ml": nref * voxel_ml, "pred_volume_ml": npred * voxel_ml,
            "fp_volume_ml": fp * voxel_ml, "fn_volume_ml": fn * voxel_ml,
            "fp_volume": fp * voxel_ml * 1000, "fn_volume": fn * voxel_ml * 1000,
            "reference_volume_voxels": nref, "prediction_volume_voxels": npred,
            "tp_voxels": tp, "fp_voxels": fp, "fn_voxels": fn, "gt_present": int(present),
            "prediction_empty": int(npred == 0), "both_empty": int(nref == npred == 0),
            "prediction_empty_miss": empty_miss, "no_overlap": no_overlap, "complete_miss": no_overlap,
            "gt_absent_prediction_present": absent_fp, "low_dice": low,
            "failure": failure_label(present, d, npred * voxel_ml),
            "rc_to_netc_voxels": int(matrix[4, 1]), "netc_to_rc_voxels": int(matrix[1, 4]),
            "rc_to_netc_fraction": float(matrix[4, 1] / matrix[4].sum()) if matrix[4].sum() else float("nan"),
            "netc_to_rc_fraction": float(matrix[1, 4] / matrix[1].sum()) if matrix[1].sum() else float("nan"),
            "error_type": ";".join(flag for flag, enabled in flags if enabled),
            "spatial_units_assumed_mm": int(unit == "unknown" or pred_unit == "unknown"),
        }
        for dt in (0.3, 0.5, 0.7):
            for ft in (0, 0.1, 0.5):
                row[f"failure_dice_{dt:g}_fp_ml_{ft:g}"] = failure_label(present, d, npred * voxel_ml, dt, ft)
        row.update(component_metrics(p, r))
        row["lesion_wise_dice"] = row["component_matched_dice"]
        row.update({f"confusion_gt{i}_pred{j}": int(matrix[i, j]) for i in range(5) for j in range(5)})
        rows.append(row)
    return rows


def write_rows(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

import math
import os
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import DBSCAN

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    import shap
except Exception:
    shap = None

MODEL_PATH = os.getenv("INFRASENSE_MODEL_PATH", "risk_model.json")
_XGB_MODEL = None
_SHAP_EXPLAINER = None


def _load_model() -> None:
    global _XGB_MODEL, _SHAP_EXPLAINER
    if _XGB_MODEL is not None or xgb is None or not os.path.exists(MODEL_PATH):
        return
    booster = xgb.XGBRegressor()
    booster.load_model(MODEL_PATH)
    _XGB_MODEL = booster
    if shap is not None:
        try:
            _SHAP_EXPLAINER = shap.TreeExplainer(_XGB_MODEL)
        except Exception:
            _SHAP_EXPLAINER = None


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _norm_category(item: Dict[str, Any]) -> str:
    raw = str(item.get("category") or item.get("defect_type") or "").strip().lower()
    if raw.startswith("drain"):
        return "drain"
    if raw.startswith("road") or raw.startswith("pothole"):
        return "road"
    if raw.startswith("light") or raw.startswith("street"):
        return "streetlight"
    return raw


def merge_nearby_duplicates(items: List[Dict[str, Any]], radius_m: float = 35.0) -> List[Dict[str, Any]]:
    if not items:
        return []
    coords_rad = np.array(
        [
            [
                math.radians(float(x.get("latitude", x.get("lat", 0)) or 0)),
                math.radians(float(x.get("longitude", x.get("lon", 0)) or 0)),
            ]
            for x in items
        ],
        dtype=float,
    )
    eps_rad = radius_m / 6371000.0
    labels = DBSCAN(eps=eps_rad, min_samples=1, metric="haversine").fit_predict(coords_rad)

    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for item, label in zip(items, labels):
        key = (_norm_category(item), int(label))
        groups.setdefault(key, []).append(item)

    merged: List[Dict[str, Any]] = []
    for cluster_idx, ((_, _), cluster) in enumerate(groups.items(), start=1):
        primary = dict(cluster[0])
        total_reports = sum(
            float(c.get("complaint_count", c.get("report_count", 1)) or 0) for c in cluster
        )
        primary["cluster_id"] = cluster_idx
        primary["merged_reports_count"] = int(total_reports)
        primary["complaint_count"] = total_reports
        merged.append(primary)
    return merged


def _feature_matrix(
    working: List[Dict[str, Any]], rainfall_boost_mm: float
) -> tuple[np.ndarray, List[Dict[str, float]]]:
    rows = []
    driver_rows = []
    for item in working:
        count = float(item.get("complaint_count", item.get("report_count", 1)) or 0)
        freq = min(count / 10.0, 1.0)
        repeat = min(float(item.get("repeat_failures", 0) or 0) / 3.0, 1.0)
        age = min(float(item.get("asset_age_years", 6) or 0) / 15.0, 1.0)
        rain = min((float(item.get("rainfall_mm", 40) or 0) + rainfall_boost_mm) / 100.0, 1.0)
        sensitive = 1.0 if item.get("near_school_or_hospital") else 0.0

        rows.append([freq, repeat, age, rain, sensitive])
        driver_rows.append(
            {
                "complaint_frequency": round(30.0 * freq, 2),
                "repeat_failure": round(25.0 * repeat, 2),
                "asset_age": round(20.0 * age, 2),
                "rainfall": round(15.0 * rain, 2),
                "nearby_schools_hospitals": round(10.0 * sensitive, 2),
            }
        )
    return np.array(rows, dtype=float), driver_rows


def compute_deck_scores(
    items: List[Dict[str, Any]],
    rainfall_boost_mm: float = 0.0,
    merge_duplicates: bool = True,
) -> List[Dict[str, Any]]:
    working = merge_nearby_duplicates(items) if merge_duplicates else [dict(x) for x in items]
    if not working:
        return []

    _, driver_rows = _feature_matrix(working, rainfall_boost_mm)
    formula_scores = np.clip(np.sum([list(d.values()) for d in driver_rows], axis=1), 0.0, 100.0)

    preds = formula_scores
    model_version = "weighted-formula-v1"
    shap_values = None

    for i, item in enumerate(working):
        item["drivers"] = driver_rows[i]
        item["base_score"] = round(float(preds[i]), 2)
        item["model_version"] = model_version
        item["cascade_lift"] = 0.0
        item["cascade_sources"] = []
        if shap_values is not None:
            sv = shap_values[i].tolist()
            item["shap_values"] = {
                "complaint_frequency": round(float(sv[0]), 3),
                "repeat_failure": round(float(sv[1]), 3),
                "asset_age": round(float(sv[2]), 3),
                "rainfall": round(float(sv[3]), 3),
                "nearby_schools_hospitals": round(float(sv[4]), 3),
            }
        else:
            item["shap_values"] = None

    for item in working:
        cat = _norm_category(item)
        lat = float(item.get("latitude", item.get("lat", 0)) or 0)
        lon = float(item.get("longitude", item.get("lon", 0)) or 0)
        if cat == "road":
            for other in working:
                if other.get("id") == item.get("id"):
                    continue
                if _norm_category(other) == "drain" and float(other.get("base_score", 0)) >= 70:
                    olat = float(other.get("latitude", other.get("lat", 0)) or 0)
                    olon = float(other.get("longitude", other.get("lon", 0)) or 0)
                    if haversine_m(lat, lon, olat, olon) <= 150:
                        item["cascade_lift"] = 5.0
                        item["cascade_sources"].append(other.get("id"))

        final_score = round(min(float(item["base_score"]) + float(item["cascade_lift"]), 100.0), 2)
        item["effective_score"] = final_score
        item["risk_score"] = final_score

        count = float(item.get("complaint_count", item.get("report_count", 1)) or 0)
        age_years = float(item.get("asset_age_years", 6) or 0)
        if final_score >= 70:
            item["triage_status"] = "repair_now"
        elif age_years >= 10 and count <= 2:
            item["triage_status"] = "inspect"
        else:
            item["triage_status"] = "watch"

    return working
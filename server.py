import json
import math
import os
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "complaints.json"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="InfraSense API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

BASE_SCORES = {
    "drainage": 70.0,
    "road": 60.0,
    "streetlight": 40.0,
}

REPAIR_COSTS = {
    "drainage": 25000,
    "road": 40000,
    "streetlight": 12000,
}


class ComplaintCreate(BaseModel):
    defect_type: Literal["drainage", "road", "streetlight"]
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    description: str = Field(..., min_length=3)
    photo_url: Optional[str] = None
    asset_age_years: float = Field(default=5.0, ge=0, le=80)
    rainfall_mm: float = Field(default=40.0, ge=0, le=500)
    near_school_or_hospital: bool = False
    repeat_failures: int = Field(default=0, ge=0, le=20)
    role: Literal["citizen", "engineer"] = "citizen"


class ResolveRequest(BaseModel):
    approved_by: str = "Ward Engineer"


def load_complaints() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_complaints(items: list[dict]) -> None:
    DATA_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compute_risk(item: dict) -> tuple[float, str, dict]:
    # Deck-aligned weighted score (0-100) using normalized operational signals
    freq_norm = min(1.0, item.get("report_count", 1) / 5.0)
    repeat_norm = min(1.0, item.get("repeat_failures", 0) / 4.0)
    age_norm = min(1.0, item.get("asset_age_years", 5.0) / 25.0)
    rain_norm = min(1.0, item.get("rainfall_mm", 40.0) / 150.0)
    facility_norm = 1.0 if item.get("near_school_or_hospital") else 0.0

    base = BASE_SCORES.get(item["defect_type"], 50.0)
    weighted = (
        0.30 * freq_norm
        + 0.25 * repeat_norm
        + 0.20 * age_norm
        + 0.15 * rain_norm
        + 0.10 * facility_norm
    ) * 100.0

    score = round(min(100.0, 0.35 * base + 0.65 * weighted), 1)
    if score >= 85:
        priority = "critical"
    elif score >= 70:
        priority = "high"
    elif score >= 50:
        priority = "medium"
    else:
        priority = "low"

    factors = {
        "complaint_frequency": round(0.30 * freq_norm * 100, 1),
        "repeat_failure": round(0.25 * repeat_norm * 100, 1),
        "asset_age": round(0.20 * age_norm * 100, 1),
        "rainfall": round(0.15 * rain_norm * 100, 1),
        "schools_hospitals": round(0.10 * facility_norm * 100, 1),
    }
    return score, priority, factors


def attach_cascade_and_sort(items: list[dict]) -> list[dict]:
    open_drains = [
        c for c in items if c["status"] == "open" and c["defect_type"] == "drainage"
    ]
    enriched = []
    for c in items:
        copy_c = dict(c)
        cascade_boost = 0.0
        cascade_note = None
        if copy_c["status"] == "open" and copy_c["defect_type"] == "road":
            nearby_drains = [
                d
                for d in open_drains
                if haversine_km(copy_c["latitude"], copy_c["longitude"], d["latitude"], d["longitude"]) <= 0.5
            ]
            if nearby_drains:
                cascade_boost = 5.0
                cascade_note = f"+5.0 cascade from {len(nearby_drains)} nearby open drain(s)"
        copy_c["effective_score"] = round(min(100.0, copy_c["risk_score"] + cascade_boost), 1)
        copy_c["cascade_note"] = cascade_note
        copy_c["estimated_cost"] = REPAIR_COSTS.get(copy_c["defect_type"], 25000)
        enriched.append(copy_c)

    enriched.sort(key=lambda x: (x["status"] == "resolved", -x["effective_score"], -x["id"]))
    return enriched


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/complaints/upload")
async def upload_photo(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format.")
    name = f"{uuid.uuid4().hex}{ext}"
    dest = UPLOAD_DIR / name
    dest.write_bytes(await file.read())
    return {"photo_url": f"/uploads/{name}"}


@app.get("/complaints")
def list_complaints():
    items = load_complaints()
    sorted_items = attach_cascade_and_sort(items)
    return {
        "total_complaints": len(sorted_items),
        "open_count": sum(1 for i in sorted_items if i["status"] == "open"),
        "items": sorted_items,
    }


@app.post("/complaints", status_code=201)
def create_complaint(payload: ComplaintCreate):
    items = load_complaints()

    # Spatial duplicate check (~0.15 km radius for open complaints of same defect type)
    for item in items:
        if item["status"] == "open" and item["defect_type"] == payload.defect_type:
            dist_km = haversine_km(
                item["latitude"], item["longitude"], payload.latitude, payload.longitude
            )
            if dist_km <= 0.15:
                item["report_count"] = item.get("report_count", 1) + 1
                item["repeat_failures"] = max(item.get("repeat_failures", 0), payload.repeat_failures)
                item["asset_age_years"] = max(item.get("asset_age_years", 0), payload.asset_age_years)
                item["rainfall_mm"] = max(item.get("rainfall_mm", 0), payload.rainfall_mm)
                item["near_school_or_hospital"] = bool(
                    item.get("near_school_or_hospital") or payload.near_school_or_hospital
                )
                if payload.photo_url:
                    item["photo_url"] = payload.photo_url
                score, priority, factors = compute_risk(item)
                item["risk_score"] = score
                item["priority"] = priority
                item["factors"] = factors
                save_complaints(items)
                return {"status": "merged_duplicate", "complaint": item}

    next_id = max([i.get("id", 0) for i in items], default=0) + 1
    record = {
        "id": next_id,
        "defect_type": payload.defect_type,
        "latitude": payload.latitude,
        "longitude": payload.longitude,
        "description": payload.description,
        "photo_url": payload.photo_url,
        "asset_age_years": payload.asset_age_years,
        "rainfall_mm": payload.rainfall_mm,
        "near_school_or_hospital": payload.near_school_or_hospital,
        "repeat_failures": payload.repeat_failures,
        "report_count": 1,
        "status": "open",
        "approved_by": None,
    }
    score, priority, factors = compute_risk(record)
    record["risk_score"] = score
    record["priority"] = priority
    record["factors"] = factors

    items.append(record)
    save_complaints(items)
    return {"status": "created", "complaint": record}


@app.patch("/complaints/{complaint_id}/resolve")
def resolve_complaint(complaint_id: int, req: Optional[ResolveRequest] = None):
    items = load_complaints()
    for item in items:
        if item.get("id") == complaint_id:
            item["status"] = "resolved"
            item["approved_by"] = (req.approved_by if req else "Ward Engineer")
            save_complaints(items)
            return {"status": "resolved", "complaint": item}
    raise HTTPException(status_code=404, detail="Complaint not found.")


@app.get("/analytics/summary")
def analytics_summary(budget: int = 100000):
    items = attach_cascade_and_sort(load_complaints())
    open_items = [i for i in items if i["status"] == "open"]

    # Forgotten-zone check: older assets (>= 10 yrs) with only 1 report
    forgotten_zones = [
        i for i in open_items if i.get("asset_age_years", 0) >= 10 and i.get("report_count", 1) <= 1
    ]

    # Greedy value-per-rupee budget optimizer for live demo clarity
    remaining = max(0, budget)
    selected_ids = []
    spent = 0
    for item in sorted(open_items, key=lambda x: -(x["effective_score"] / max(1, x["estimated_cost"]))):
        cost = item["estimated_cost"]
        if cost <= remaining:
            selected_ids.append(item["id"])
            remaining -= cost
            spent += cost

    return {
        "budget": budget,
        "spent": spent,
        "remaining": remaining,
        "selected_ids": selected_ids,
        "forgotten_zones": forgotten_zones,
    }
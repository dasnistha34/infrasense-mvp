from fastapi import FastAPI

app = FastAPI(
    title="INFRASENSE",
    description="Predictive Infrastructure Maintenance System",
    version="1.0"
)

@app.get("/")
def home():
    return {
        "project": "INFRASENSE",
        "message": "Fix It Before It Fails",
        "status": "Running Successfully"
    }

@app.get("/complaints")
def complaints():
    return {
        "total_complaints": 0,
        "message": "Complaint management system is ready"
    }
@app.get("/complaints")
def complaints():
    return {
        "total_complaints": 0,
        "message": "InfraSense complaint system is ready"
    }
    from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

app = FastAPI(title="InfraSense API")

class ComplaintIn(BaseModel):
    defect_type: Literal["road", "drainage", "streetlight"]
    description: str = Field(..., min_length=3, max_length=300)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    photo_url: str | None = None

complaints: list[dict] = []

@app.get("/complaints")
def get_complaints():
    return {
        "total_complaints": len(complaints),
        "message": "Complaint management system is ready",
        "items": complaints,
    }

@app.post("/complaints", status_code=201)
def create_complaint(payload: ComplaintIn):
    # Simple duplicate check: same defect type within ~0.001 deg (~111m)
    for item in complaints:
        if (
            item["defect_type"] == payload.defect_type
            and abs(item["latitude"] - payload.latitude) < 0.001
            and abs(item["longitude"] - payload.longitude) < 0.001
        ):
            item["report_count"] += 1
            return {"status": "merged_duplicate", "complaint": item}

    new_item = {
        "id": len(complaints) + 1,
        **payload.model_dump(),
        "status": "open",
        "report_count": 1,
        "risk_score": 50,
    }
    complaints.append(new_item)
    return {"status": "created", "complaint": new_item}
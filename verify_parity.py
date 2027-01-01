import json
from scoring import compute_deck_scores
with open("complaints.json", "r", encoding="utf-8") as f:
    items = json.load(f)
scored = compute_deck_scores(items, rainfall_boost_mm=0.0, merge_duplicates=True)
assert len(scored) == 3, f"Expected 3 records, got {len(scored)}"
statuses = {row["triage_status"] for row in scored}
assert {"repair_now", "inspect"}.issubset(statuses), f"Missing triage states: {statuses}"
road = next(r for r in scored if r["id"] == 2)
assert road["cascade_lift"] == 5.0, f"Expected +5 cascade lift on road #2, got {road['cascade_lift']}"
print("PARITY CHECK PASSED:", [(r["id"], r["triage_status"], r["risk_score"], r["cascade_lift"]) for r in scored])

"""Base for the overnight runs: the newest distilled checkpoint if it holds narrow gaps
(gap L0 >= 0.9 at 0.5-0.8 m/s) and the flat route suite (1.0), otherwise BEST (D1 s43/700)."""
import json, glob
BEST = "logs/a1_D1_prior_s43/20261122_155650/ckpt_000700.pt"
best, pick = -1, BEST
try:
    s = json.load(open("logs/terrain_validation/DS3_confirm/summary.json"))["summary"]
    r = json.load(open("logs/waypoint_v2_validation/DS3_flat_check/summary.json"))
    r = r.get("summary", r)
    for lab, v in s.items():
        g0 = v["by_type"]["gap"]["levels"]["0"]["success_rate"]
        obst = sum(v["by_type"][k]["success_rate"] for k in ("hurdle", "step", "gap"))
        route = next((x["completion"] for l, x in r.items() if isinstance(x, dict) and l == lab), 0)
        if g0 >= 0.9 and route >= 1.0 and obst > best:
            best, pick = obst, v["checkpoint"]
except Exception as e:
    print("# fallback:", e)
print(pick)

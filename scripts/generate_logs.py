"""Generate synthetic maintenance logs (clearly labelled as synthetic).

    python scripts/generate_logs.py --rows 200 --out data/sample_docs/maintenance_logs.csv

Deterministic (fixed seed) so the index and evaluation are reproducible.
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

EVENTS = {
    "Conveyor drive motor": [
        ("overheating, overload relay tripped", "fan cover choked with ore dust", "cleaned fan cover and fins, current back to nameplate"),
        ("high vibration on bearing housing", "misalignment after motor replacement", "laser alignment done, vibration normal"),
        ("bearing noise", "under-lubricated bearing", "greased as per lubrication plate, drain plug opened"),
    ],
    "Cooling water pump": [
        ("crackling noise, low discharge pressure", "suction strainer clogged causing cavitation", "strainer cleaned, NPSH margin restored"),
        ("seal leakage at gland", "pump ran dry during start-up", "cartridge seal replaced, priming check added to SOP"),
        ("low flow", "worn impeller wear rings", "wear rings replaced, flow back to duty point"),
    ],
    "Belt conveyor": [
        ("belt running to one side", "material build-up on return idlers", "idlers cleaned and belt trained"),
        ("belt slippage on drive pulley", "take-up counterweight jammed", "take-up freed, lagging inspected"),
        ("seized idler", "idler bearing failure", "idler replaced, thermal scan scheduled"),
    ],
    "Hot strip mill": [
        ("rolled-in scale on coils", "blocked descaler nozzles", "nozzles cleaned, header pressure verified"),
        ("scratches along rolling direction", "seized table roll", "table roll replaced"),
        ("crazing on strip surface", "uneven laminar cooling", "cooling header nozzles cleaned"),
    ],
}
AREAS = {"Conveyor drive motor": "Raw material handling", "Cooling water pump": "Pump house",
         "Belt conveyor": "Sinter plant", "Hot strip mill": "Hot strip mill"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("data/sample_docs/maintenance_logs.csv"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    start = date(2025, 1, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["log_id", "date", "equipment", "area", "symptom", "root_cause", "action", "downtime_hours", "note"])
        for i in range(1, args.rows + 1):
            eq = rng.choice(list(EVENTS))
            symptom, cause, action = rng.choice(EVENTS[eq])
            d = start + timedelta(days=rng.randint(0, 690))
            w.writerow([f"ML-{i:04d}", d.isoformat(), eq, AREAS[eq], symptom, cause, action,
                        round(rng.uniform(0.5, 12), 1), "synthetic record for demo"])
    print(f"Wrote {args.rows} synthetic logs to {args.out}")


if __name__ == "__main__":
    main()

"""Balanced version of the N45 (2025) dataset.

The original dataset (n45_2025.py) distributes load and generation by price
area from data sheets and a predefined energy mix. In that form, scheduled
generation plus VSC injection is about 1 120 MW below the total load, so the
slack generator G3300-1 (1000 MVA, scheduled 787.5 MW) ends at about 2 340 MW
and the initial state is not in equilibrium.

This module loads the original dataset unchanged and makes two adjustments:
  1. The active power P of all generators except the slack generator is
     scaled by GENERATION_SCALE. This keeps the regional distribution and the
     energy mix, and brings the slack generator back to its scheduled output.
  2. The HVDC set-points p_ref are limited to +-1 pu (SE_4-LT and FI-EE were
     set slightly above their rating).

Use it in the simulation scripts with:
    from tops.ps_models import n45_2025_balanced as model_data
"""

import numpy as np

from tops.ps_models import n45_2025 as original

SLACK_GENERATOR = "G3300-1"
GENERATION_SCALE = 1.0427      # Gives slack output = scheduled 787.5 MW


def load():
    model = original.load()

    # 1. Scale the active power of all generators except the slack generator.
    gen_table = model["generators"]["GEN"]
    header = list(gen_table[0])
    for row in gen_table[1:]:
        if row[header.index("name")] != SLACK_GENERATOR:
            row[header.index("P")] *= GENERATION_SCALE

    # 2. Limit HVDC set-points to their rating (wind units are unchanged).
    vsc_table = model["vsc"]["VSC_SI"]
    header = list(vsc_table[0])
    for row in vsc_table[1:]:
        if not str(row[header.index("name")]).startswith("WG"):
            p_ref = row[header.index("p_ref")]
            row[header.index("p_ref")] = float(np.clip(p_ref, -1.0, 1.0))

    return model

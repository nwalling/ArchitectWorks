"""Big Sur's native plants, modelled here instead of downloaded.

Poly Haven's plants were photographed in South Africa and Europe; none of
them grows on the Big Sur coast. ``blendgen/nativeplants.py`` builds these
from their field marks (sizes, leaf counts, shapes, colours at the end of
August) and writes each the way Poly Haven ships a model, so the planting
and the web copies use them as they use the downloaded ones. ``aw assets``
makes them into ``models/<id>/<id>_v<VERSION>.blend`` beside the downloads.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# Bump when what nativeplants.py makes changes: the file name carries it, so
# the planting and the web copies pick up the new models.
VERSION = 2

SCRIPT = Path(__file__).resolve().parents[2] / "blendgen" / "nativeplants.py"

NATIVES = {
    "dudleya_farinosa": "bluff lettuce (Dudleya farinosa): clumps of small chalky rosettes, red-tipped in the sun, on the sea bluffs; pale yellow flowers on red stalks through the summer",
    "dudleya_caespitosa": "sea lettuce (Dudleya caespitosa): bigger, greener rosettes, many to a clump, on coastal rock",
    "hesperoyucca_whipplei": "chaparral yucca, Our Lord's candle (Hesperoyucca whipplei): a ball of stiff blue-grey spines; it blooms once, on a stalk 2 to 4 m tall, and dies, so some hold up dry stalks of seed capsules",
    "sedum_spathulifolium": "Pacific stonecrop (Sedum spathulifolium): mats of tiny blue-grey and purple rosettes",
    "eriogonum_latifolium": "coast buckwheat (Eriogonum latifolium): grey-green mounds with round flower heads, white and pink going to rust by late summer",
}


def blend_path(root: Path, mid: str) -> Path:
    return root / "models" / mid / f"{mid}_v{VERSION}.blend"


def write(mid: str, root: Path, log=print) -> dict:
    """Make the model (once per VERSION); return its index entry."""
    if mid not in NATIVES:
        raise KeyError(f"no native plant {mid!r}; known: {', '.join(NATIVES)}")
    dest = blend_path(root, mid)
    if not dest.exists():
        from architectworks.web import python_for_blender

        log(f"  native {mid} (modelled here)")
        cmd = python_for_blender()
        cmd += [str(SCRIPT), "--"] if len(cmd) > 1 else [str(SCRIPT)]
        proc = subprocess.run(cmd + [mid, str(dest)], capture_output=True, text=True)
        if proc.returncode != 0 or not dest.exists():
            log(proc.stdout[-2000:] + proc.stderr[-2000:])
            raise SystemExit(f"could not model {mid}")
        for line in proc.stdout.splitlines():
            if line.startswith("[natives]"):
                log("    " + line[len("[natives] ") :])
    return {"blend": str(dest.relative_to(root)), "generated": True, "version": VERSION, "note": NATIVES[mid]}

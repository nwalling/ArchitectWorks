"""The site: where the sun is, which way is north, and what the resolver
hands Blender (and later Unreal) to build the ground and planting from."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

from shapely.ops import unary_union

from architectworks.spec.model import BuildingSpec
from architectworks.units import to_metres


def sun_position(latitude: float, longitude: float, utc_offset: float, date: str, time: str) -> tuple[float, float]:
    """(azimuth, elevation) in degrees; azimuth clockwise from true north.
    NOAA's simplified solar position, good to a fraction of a degree."""
    d = dt.date.fromisoformat(date)
    hh, mm = (int(x) for x in time.split(":"))
    day = d.timetuple().tm_yday
    hour = hh + mm / 60.0
    g = 2 * math.pi / (366 if d.year % 4 == 0 and (d.year % 100 or d.year % 400 == 0) else 365) * (day - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    time_offset = eqtime + 4 * longitude - 60 * utc_offset
    tst = hh * 60 + mm + time_offset
    ha = math.radians(tst / 4 - 180)
    lat = math.radians(latitude)
    cos_zen = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    zen = math.acos(max(-1.0, min(1.0, cos_zen)))
    el = 90 - math.degrees(zen)
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(decl) * math.cos(lat))) + 180
    return az % 360, el


def plan_direction(true_north_deg: float, azimuth_deg: float) -> tuple[float, float]:
    """Plan unit vector for a compass bearing (clockwise from true north)."""
    a = math.radians(true_north_deg - azimuth_deg)
    return math.cos(a), math.sin(a)


def resolve_site(spec: BuildingSpec, footprints: list, points: dict | None = None, outdoor: list | None = None, roof_planting: list | None = None, floors: list | None = None, sunken: list | None = None) -> dict[str, Any] | None:
    site = spec.site
    if site is None:
        return None
    points = points or {}

    def point(ref) -> list[float]:
        if isinstance(ref, str):
            if ref not in points:
                raise ValueError(f"site: unknown point {ref!r}")
            return [float(v) for v in points[ref]]
        return [to_metres(ref[0]), to_metres(ref[1])]

    t = site.terrain
    datum = spec.levels[spec.datum].elev
    az, el = sun_position(site.location.latitude, site.location.longitude, site.location.utc_offset, site.sun.date, site.sun.time)
    sx, sy = plan_direction(site.true_north, az)
    # the building, its floors where they span between footprints, and its
    # decks: the ground stays below them and planting keeps off
    outline = unary_union([fp.polygon for fp in footprints] + list(floors or []) + list(outdoor or [])).buffer(0.3).simplify(0.05)
    # exteriors and holes alike: an enclosed courtyard is outside the building
    rings = [list(map(list, r.coords)) for g in getattr(outline, "geoms", [outline]) for r in (g.exterior, *g.interiors)]
    return {
        "location": site.location.model_dump(),
        "true_north_deg": float(site.true_north),
        "north": list(plan_direction(site.true_north, 0.0)),
        "grade_m": to_metres(spec.levels[site.grade].elev - datum),
        "sun": {"date": site.sun.date, "time": site.sun.time, "azimuth_deg": round(az, 2), "elevation_deg": round(el, 2), "direction": [sx * math.cos(math.radians(el)), sy * math.cos(math.radians(el)), math.sin(math.radians(el))]},
        "terrain": {
            "source": t.source,
            "pad_m": to_metres(t.pad),
            "blend_m": to_metres(t.blend),
            "extent_m": to_metres(t.extent),
            "clear_m": to_metres(t.clear),
            "mow_m": to_metres(t.mow),
            "bare": [point(q) for q in t.bare],
            "beds": {"out_m": to_metres(t.beds.out), "ground": spec.types.materials[t.beds.ground].unreal} if t.beds else None,
            "relief_m": to_metres(t.relief),
            "wavelength_m": to_metres(t.wavelength),
            "fall": [math.cos(math.radians(t.fall)), math.sin(math.radians(t.fall))],
            "grade": t.grade,
            "hills_m": to_metres(t.hills),
            "seed": t.seed,
            "ground": spec.types.materials[t.ground].unreal,
        },
        "planting": [
            {"model": p.model, "source": "polyhaven" if p.polyhaven else "native", "count": p.count, "near_m": to_metres(p.near), "far_m": to_metres(p.far), "scale": list(p.scale), "spacing_m": to_metres(p.spacing), "controls": dict(p.controls), "cover": p.cover, "bearing": list(p.bearing) if p.bearing else None, "clear_views": p.clear_views, "garden": p.garden, "drift_m": to_metres(p.drift)}
            for p in site.planting
        ],
        # plants on the living roofs and in pots indoors, placed by the resolver: [x, y, z, rot, scale] each
        "roof_planting": list(roof_planting or []),
        "photos": [
            {
                "name": ph.name,
                "file": ph.file,
                "at": point(ph.at),
                "eye_m": to_metres(ph.eye),
                "heading_deg": float(ph.heading),
                "pitch_deg": float(ph.pitch),
                "roll_deg": float(ph.roll),
                "fov_deg": float(ph.fov),
                # plan unit vector of the heading, level
                "direction": list(plan_direction(site.true_north, ph.heading)),
                "note": ph.note,
                "source": ph.src.model_dump(exclude_none=True),
            }
            for ph in site.photos
        ],
        "outline": rings,
        # the floors below grade, which the ground must clear, not only pass under
        "sunken": [list(map(list, r.coords)) for p in sunken or [] for r in (p.exterior, *p.interiors)],
        "sky": site.sky.model_dump() if site.sky else None,
        "source": site.src.model_dump(exclude_none=True),
    }

#!/usr/bin/env python3
"""Check Marlinks-NS ship_info against open AIS: VLIZ OpenAIS vessel density.

The paper's AIS came from the cable operator, and the cable route is
withheld, so the counts in Sec. 2.3 and 4.2 cannot be redone. What open AIS
can check is the vessel mix:
- per window, the dataset labels the nearest vessel's type;
- among windows with y < 1000 m, the type shares approximate vessel-time
  near the cable;
- OpenAIS hour_in_cell by AIS class gives vessel-time shares for the sea off
  Zeebrugge in June 2023, the month of the campaign.

  sub_ais_check.py <shipinfo_types.json> [cache_dir]

shipinfo_types.json: {"types_near": {...}, "types_all": {...}}, counts of
ship_info/type over windows with y < 1000 and over all windows.
"""
import json, math, os, sys, urllib.request, collections

WFS = ("https://geo.vliz.be/geoserver/OpenAIS/wfs?service=WFS&version=2.0.0&request=GetFeature"
       "&typeNames=OpenAIS:vessel_density&outputFormat=application/json"
       "&CQL_FILTER=year='2023'%20AND%20month='Jun'%20AND%20BBOX(geom,2.95,51.30,3.50,51.65,'CRS:84')")
PORT = (3.205, 51.335)          # Zeebrugge harbour mouth (approx.)
BAND_KM = (8, 30)               # offshore band; the segment lies ~15-17 km along a 28 km cable

# ship_info (web-scraped vessel type) -> AIS ship-type class used by OpenAIS
MAP = {
    "Cargo": ["Container Ship", "Ro-Ro Cargo Ship", "Vehicles Carrier", "General Cargo Ship", "Bulk Carrier",
              "Refrigerated Cargo Ship", "Cargo ship"],
    "Tanker": ["Chemical/Oil Products Tanker", "LPG Tanker", "Crude Oil Tanker", "LNG Tanker", "Oil Products Tanker",
               "Bitumen Tanker", "Liquefied Gas", "Bunkering Tanker", "CO2 Tanker", "Fruit Juice Tanker"],
    "Dredging": ["Hopper Dredger"],
    "Fishing": ["Fishing vessel", "Fishing Vessel"],
    "Passenger": ["Passenger (Cruise) Ship"],
    "Military": ["Military ops"],
    "Law Enforcement": ["Law enforcment", "Patrol Vessel"],
    "Tug": ["Tug", "Offshore Tug/Supply Ship", "Salvage Ship"],
    "Pilot": ["Pilot Vessel"],
    "Sailing": ["Sailing vessel"],
    "Pleasure Craft": [],
    "Other": ["Utility Vessel", "Research Vessel", "Other type"],
    "Unknown": ["Unknown"],
}
REC = ("Sailing", "Pleasure Craft")


def km(a, b):
    return math.hypot((a[0] - b[0]) * 111.32 * math.cos(math.radians(51.4)), (a[1] - b[1]) * 110.57)


def shares(counter, drop=()):
    c = {k: v for k, v in counter.items() if k not in drop}
    s = sum(c.values())
    return {k: round(100 * v / s, 1) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


def main(types_json, cache):
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, "jun2023_zeebrugge.json")
    if not os.path.exists(f):
        urllib.request.urlretrieve(WFS, f)
    cells = collections.defaultdict(dict)
    for ft in json.load(open(f))["features"]:
        p = ft["properties"]
        ring = ft["geometry"]["coordinates"][0][:-1]
        cells[p["gid"]][p["type"]] = p["hour_in_cell"]
        cells[p["gid"]]["_c"] = (sum(x for x, _ in ring) / len(ring), sum(y for _, y in ring) / len(ring))
    off = [c for c in cells.values() if "All" in c and BAND_KM[0] <= km(c["_c"], PORT) <= BAND_KM[1]]
    off.sort(key=lambda c: -c["All"])
    top = off[:max(1, len(off) // 10)]

    def ais(cs):
        t = collections.Counter()
        for c in cs:
            for k, v in c.items():
                if k not in ("_c", "All"):
                    t[k] += v
        return t

    inv = {s: k for k, v in MAP.items() for s in v}
    d = json.load(open(types_json))
    ds = {}
    for key in ("types_near", "types_all"):
        t = collections.Counter()
        for s, n in d[key].items():
            t[inv.get(s, "Other")] += n
        ds[key] = t
    unmapped = sorted(set(d["types_all"]) - set(inv))
    out = {
        "source": {"openais": "VLIZ OpenAIS vessel_density, doi:10.14284/589, June 2023, AISHub-derived",
                   "bbox": [2.95, 51.30, 3.50, 51.65], "band_km_from_port": BAND_KM,
                   "cells_band": len(off), "cells_busiest_10pct": len(top)},
        "unmapped_ship_info_types": unmapped,
        "with_unknown": {
            "openais_band": shares(ais(off)), "openais_busiest": shares(ais(top)),
            "dataset_near_1km": shares(ds["types_near"]), "dataset_all": shares(ds["types_all"])},
        "known_types_only": {
            "openais_band": shares(ais(off), drop=("Unknown", "Not Available", "Reserved", "Spare")),
            "openais_busiest": shares(ais(top), drop=("Unknown", "Not Available", "Reserved", "Spare")),
            "dataset_near_1km": shares(ds["types_near"], drop=("Unknown",)),
            "dataset_all": shares(ds["types_all"], drop=("Unknown",))},
        "recreational_pct": {
            "openais_band": round(sum(shares(ais(off)).get(k, 0) for k in REC), 1),
            "openais_busiest": round(sum(shares(ais(top)).get(k, 0) for k in REC), 1),
            "dataset_near_1km": round(sum(shares(ds["types_near"]).get(k, 0) for k in REC), 2),
            "dataset_all": round(sum(shares(ds["types_all"]).get(k, 0) for k in REC), 2)},
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")

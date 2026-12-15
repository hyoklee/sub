# Concept: checking the labels against open AIS (June 2023)

**Question.** Can the paper's AIS-derived claims be checked with past AIS
tracking data?

## What AIS is available

| Source | Coverage | Use here |
|---|---|---|
| Paper's AIS (cable operator) | the campaign, raw MMSI tracks | not released (§3: MMSIs, raw AIS and the cable route are withheld) |
| [VLIZ OpenAIS vessel density](https://doi.org/10.14284/589) | Belgian North Sea, monthly, about 1 km² hexagons, by AIS ship class, from AISHub | **used**: June 2023 |
| EMODnet Human Activities vessel density | Europe, monthly, by ship type, 2017–2023 | not used; same kind of aggregate |
| VLIZ Westhinder hydrophone + AIS | 2023-10-27 → 2024-02-19 | no overlap with 16–25 June 2023 |
| MarineTraffic, Spire and similar | raw history | commercial; not used |

So raw tracks for the campaign are not openly available. The paper's AIS
counts cannot be redone:
- §2.3: 745 vessels and 64,417 reports;
- §4.2: 565 MMSIs, 1,033 passages, 97–122 per day and 507 / 526 by
  direction.

## The OpenAIS layer

`OpenAIS:vessel_density`, WFS at `geo.vliz.be`. The method is in Meyer et
al., Data in Brief 51 (2023) 109746.

| Field | Meaning |
|---|---|
| `hour_in_cell` | vessel time in the cell, built from segments between consecutive AIS messages; daily values aggregated per month |
| `track_count_in_cell` | documented as "unique tracks", but values of 1,800–6,000 a day near the port show it is not a vessel count; not used |
| `type` | AIS self-reported ship class (Cargo, Tanker, Dredging, Fishing, Sailing, Pleasure Craft, …) |

## Check: vessel mix

Script and output:
[../src/ref/sub_ais_check.py](../src/ref/sub_ais_check.py) →
[../bench/sub/results/ais_check.json](../bench/sub/results/ais_check.json).

**How the two sides are built.**
- **Dataset:** `ship_info/type` holds the nearest vessel's web-scraped type
  for each 10-s window. Among windows with y < 1,000 m, the type shares
  approximate vessel time near the segment. The 33 types are mapped to AIS
  classes.
- **OpenAIS:** `hour_in_cell` shares by class for June 2023, in two sets:
  - all cells 8–30 km from Zeebrugge harbour mouth (968 cells);
  - the busiest 10% of those (96 cells), as a stand-in for the fairways.
  - The cable route is withheld, so the cells within 1 km of the segment
    cannot be selected.

**Shares of vessel time (%), known types only:**

| class | dataset, nearest within 1 km | dataset, all windows | OpenAIS busiest 10% | OpenAIS all offshore |
|---|---|---|---|---|
| Cargo | 58.8 | 51.2 | 25.8 | 21.3 |
| Tanker | 24.3 | 21.7 | 14.8 | 10.8 |
| Dredging | 11.0 | 18.5 | 8.4 | 12.6 |
| Fishing | 1.9 | 3.7 | 4.4 | 13.2 |
| Tug | 0.9 | 0.8 | 7.2 | 5.0 |
| **Sailing + Pleasure Craft** | **0.1** | **0.04** | **33.0** | **28.0** |

With "Unknown" kept, recreational time is 28.3% (busiest) and 23.7% (all).
The dataset has 3.6% "Unknown" near the cable.

**Consistent.**
- Commercial traffic dominates the fairways. Cargo ranks first on both
  sides, and in the busiest cells tankers rank above fishing, as in the
  dataset. Across all offshore cells, fishing (13.2%) exceeds tankers
  (10.8%).
- Dredging is substantial on both sides. Zeebrugge's access channels are
  kept open by hopper dredgers, and the segment crosses a dredged fairway
  (§2.5).

**Inconsistent (I-10).**
- Recreational vessels are almost absent from the labels:
  - "Pleasure Craft" never occurs;
  - "Sailing vessel" occurs in 28 of 74,771 windows.
- Yet sailing and pleasure craft are a quarter to a third of the vessel
  time offshore Zeebrugge in June 2023. Fishing is also low (1.9% near the
  cable against 4–13%).
- The paper describes no filter: no Class-A-only feed, no minimum size, no
  exclusion of recreational craft.
- So `y` behaves like "distance to the nearest *commercial or other large*
  AIS vessel", not to the nearest vessel. A window whose closest vessel was
  a yacht is labelled with a farther ship, or "no vessel nearby".
- **Possible causes, not verified:** the operator's AIS feed held only
  Class A transponders, or the web-scraped metadata step dropped vessels
  without IMO records.

**Limits.**
- The segment's position is unknown, so the OpenAIS cells are a proxy.
- OpenAIS covers the whole of June; the campaign ran 16–25 June.
- AISHub coverage differs from the operator's receiver.
- AIS class is self-reported, while `ship_info` types are web-scraped.
- Small craft are acoustically weak, so the omission may matter less for
  detection than for the meaning of the labels.

Related: [concept-labels-and-ship-info.md](concept-labels-and-ship-info.md),
[concept-paper-vs-data.md](concept-paper-vs-data.md).

# Concept: could this approach count ships in the Strait of Hormuz?

Asked on 2026-12-13: can the paper's approach analyse how many ships are
currently passing through the Strait of Hormuz?

**Short answer: not as published, and not "currently".**
- The method answers a different question (is the nearest vessel within
  1 km?).
- It was trained on one site in the North Sea.
- There is no data from Hormuz to run it on.

A Hormuz version could count ships crossing a cable over time, with new
data, new labels and retraining.

## What the paper's method does

- **Sensor:** one fibre-optic cable used as a distributed microphone. Here
  it is a 2.55 km segment of a 28 km cable buried 1.4–7.2 m below the
  seabed offshore Zeebrugge, Belgium ([source-paper.md](source-paper.md)).
- **Output per 10-s window:**
  - is the nearest AIS vessel within 1,000 m? Reproduced accuracy is about
    87–89%;
  - how far is it? Global MAE is about 800–930 m
    ([concept-xgboost-baseline.md](concept-xgboost-baseline.md)).
- **Labels:** AIS positions interpolated to the cable. Each window carries
  only the *nearest* vessel's distance, type, length and beam
  ([concept-labels-and-ship-info.md](concept-labels-and-ship-info.md)).

## Why it cannot answer the question as asked

1. **It does not count.** The label is the single nearest vessel, so two
   ships near the cable look like one. A count needs labels for every
   vessel in range and a model that separates them.
2. **It needs a cable and an interrogator in the strait.**
   - A DAS interrogator must be attached to a fibre there, which needs the
     cable operator.
   - Neither the paper nor this project has such data.
   - The Zenodo record is a ten-day recording from June 2023, not a live
     feed.
3. **The model would not transfer.** It was trained on one shallow North
   Sea site, with its seabed, noise and traffic mix. Hormuz differs in
   depth, seabed, ambient noise and vessel mix (large tankers dominate).
   It would need retraining with local AIS labels.
4. **"Currently" is an AIS question.** A live count of ships in the strait
   comes from AIS tracking services and maritime security reporting, not
   from a model trained on a 2023 North Sea recording.

## What a Hormuz version could do

- **Coverage:** transit traffic follows a traffic separation scheme of two
  lanes, each about 2 nautical miles wide, with a separation zone between
  them.
  - A cable running *across* the lanes would have nearly every transiting
    ship pass within 1 km of some channel.
  - So coverage is not the obstacle, provided the cable crosses the lanes
    and enough of it is interrogated (several km, not 2.55 km).
  - This corrects an earlier answer in this conversation, which said most
    traffic would never come near the cable. That holds only for a cable
    that does not cross the lanes.
- **Counting passages over time:** the paper already counts vessel
  passages over its cable using AIS (§4.2). An acoustic version needs a
  per-channel detector plus tracking of each crossing along the cable.
- **Ships with AIS switched off:** DAS hears ships whether or not they
  transmit AIS, and that would be its main value there. A model trained
  only on AIS-labelled ships would still need checking against ships
  without AIS.

## What it would take

1. Access to a cable crossing the shipping lanes, and an interrogator.
2. Weeks of recording with time-aligned AIS for labels, with *all* vessels
   in range, not only the nearest.
3. A detector or counter trained on that site.
4. Validation against AIS, including the windows where AIS is silent.

Related: [overview.md](overview.md), [concept-paper-vs-data.md](concept-paper-vs-data.md).

## Are there cables under the strait? (checked 2026-12-13)

Yes. Every telecom system serving the Gulf states has to cross Hormuz.

**Which systems.** Sources from 2026 differ on the count:
- one lists six live systems: 2Africa, AAE-1, FALCON, Gulf Bridge
  International (GBI), Tata TGN-Gulf and OMRAN/EPEG;
- another counts five;
- counts of 15–20 include regional branches.

Check the inventory against TeleGeography's map before relying on it.

**Status and politics.**
- **Route:** TeleGeography reports that the cables were laid in Omani
  waters through the strait.
- **2Africa Pearls:** construction of the Gulf extension was suspended in
  2026 during the conflict.
- **Iran:** has threatened to place cables crossing the strait under
  Iranian permits.

**How they differ from the Zeebrugge cable.** The paper's cable was 28 km,
unrepeatered and laid for power-cable monitoring, in water about 20 m deep.
The Hormuz cables differ in four ways:
1. **Repeaters.** Long-haul systems are repeatered. DAS backscatter does
   not pass optical amplifiers, so only the span from a landing station
   (or an offshore interrogator) to the first repeater can be sensed.
   Whether that span crosses the traffic separation lanes depends on each
   route.
2. **Fibre.** A dark fibre, or a method that shares a working fibre, plus
   the operator's consent.
3. **Site.** The channel is deeper (tens of metres to over 100 m), with a
   different seabed and burial. The paper's model would need retraining.
4. **Access.** The cables land in Oman, the UAE and Iran, in a contested
   area.

**Corrections.** Two statements in the conversation's first answer were
wrong:
- it said AAE-1 lands at Fujairah to avoid the strait, but AAE-1 is
  listed among the systems crossing it;
- it gave 2Africa Pearls as a crossing system without noting that its
  construction is suspended.

Sources:
[TeleGeography](https://resources.telegeography.com/submarine-cable-infrastructure-strait-hormuz),
[Maritime Executive](https://maritime-executive.com/article/why-network-engineers-are-worried-if-strait-of-hormuz-crisis-persists),
[RCR Wireless](https://rcrwireless.com/20260316/carriers/war-submarine-cable),
[Submarine Networks](https://www.submarinenetworks.com/en/nv/insights/war-in-the-gulf-severs-the-world-s-digital-arteries).

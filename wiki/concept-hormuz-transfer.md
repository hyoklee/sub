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

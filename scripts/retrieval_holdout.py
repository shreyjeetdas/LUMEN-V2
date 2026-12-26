"""Frozen synthetic evaluation. Each target has one source-only sentence and a distinct prompt."""

import hashlib
import json

# Source, question and reference. Only the first column is indexed.
RECORDS = """At Torven East the greenhouse vents open automatically above 32 degrees.|At what temperature does Torven East start airing out its glasshouse?|32 degrees
Night irrigation at Torven West releases 18 litres per bed.|Torven West waters each bed after sunset. How much water is it allowed?|18 litres
Aster Weir diverts spring runoff into cistern number nine.|Where is it that Aster Weir sends meltwater?|cistern number nine
Aster Walk keeps its nursery soil at a moisture fraction of 38 percent.|Specify the target dampness for the nursery at Aster Walk.|38 percent
The servo marked ZT-140/7 needs 14 volts on the control pin.|For ZT-140/7, give the control voltage.|14 volts
A continuous current of 350 milliamps is permitted through ZT-140/8.|State the amperage limit for ZT-140/8 in milliamps.|350 milliamps
Connector RZ.19-B accepts four shielded leads.|Can you tell me the number of screened wires that fit RZ.19-B?|four
The optical bus BX-044 operates at a wavelength of 850 nanometres.|BX-044 transmits light at which wavelength?|850 nanometres
Only ceramic fragments predate the flood in the excavation at Morra Bluff.|Name the material of the pre-flood finds at Morra Bluff.|ceramic
Morra Bay yielded sixteen bronze arrowheads below the ash layer.|What turned up beneath the volcanic deposit at Morra Bay?|sixteen bronze arrowheads
In Room Seven of the Cinder Gallery, a fresco depicts a heron.|Which bird features in the wall painting in Cinder Gallery room seven?|heron
Cinder Quarters dates its surviving manuscript to the twelfth century.|How old is the handwritten volume at Cinder Quarters in terms of century?|twelfth
The Fennel Sound buoy broadcasts a storm warning with three short pulses.|Describe Fennel Sound's bad weather signal.|three short pulses
Fennel Shoal reduces vessel speed to six knots at low tide.|Give the low water speed restriction near Fennel Shoal.|six knots
Vessels entering the Eider Cut require clearance from the harbour master.|Whose approval is it necessary to obtain to sail into Eider Cut?|harbour master
Navigation through Eider Reach stops during fog.|Under what weather conditions is passage suspended on Eider Reach?|fog
Raster format PX-22 preserves transparency in an auxiliary alpha plane.|Where is opacity information stored by PX-22?|auxiliary alpha plane
Raster format PX-220 stores a maximum of 256 palette entries.|What is the colour table ceiling in PX-220?|256
Protocol MUX/3.1 permits seven subscribers per stream.|Count the listeners that a MUX/3.1 feed can support.|seven
Protocol MUX/3.2 sets the reconnect delay to 750 milliseconds.|If MUX/3.2 disconnects, how long until it retries?|750 milliseconds
At Calder Hall a quartet performs on Thursday mornings.|Which weekday has live chamber music at Calder Hall?|Thursday
Calder Court lends double basses against a deposit of 95 crowns.|How large is the refundable security for a double bass at Calder Court?|95 crowns
The second act of Glass Weather runs for 54 minutes.|Give the duration of act two in Glass Weather.|54 minutes
Glass Winter calls for two oboes and a single bassoon.|Besides oboes, which instrument does Glass Winter require?|bassoon
On the Fenwick North course, cyclists must dismount at the wooden bridge.|Where is it mandatory to get off your bike on Fenwick North?|wooden bridge
Fenwick South gains 428 metres of elevation over its final ascent.|Report the vertical climb for the last hill on Fenwick South.|428 metres
The Halcyon Peak ascent requires a permit signed by a ranger.|Can you identify who signs climbing permission for Halcyon Peak?|ranger
Halcyon Path restricts groups to eight walkers in winter.|What is the winter party size cap on Halcyon Path?|eight walkers
Printer DT-882 uses a nozzle with a diameter of 0.6 millimetres.|What bore size is specified for DT-882?|0.6 millimetres
Printer DT-882A heats its build plate to 78 degrees.|How hot does the platform get on DT-882A?|78 degrees
The pressure vessel designated QD:41 withstands 620 kPa.|List the rated pressure for QD:41.|620 kPa
The QD:42 vessel shell consists of titanium.|Which metal forms the casing of QD:42?|titanium
A suspension of luminous plankton produces the blue glow in the cave pool.|Why does the subterranean water shine blue?|luminous plankton
The albino hedgehog underwent rehabilitation for six weeks before release.|How much recovery time did the white hedgehog need before returning to the wild?|six weeks
An amber resin seals the violin soundboard against humidity.|What protects the violin from moisture?|amber resin
Bats shelter inside hollow sycamores during daylight.|Where do bats roost while the sun is up?|hollow sycamores
The brass sundial is calibrated for latitude 48 degrees north.|Which latitude is the brass sundial designed for?|48 degrees north
A chipped ruby on the coronation sceptre was replaced by a garnet.|What stone took the place of the damaged jewel on the royal staff?|garnet
The chess club awards its novice trophy to the highest scoring debutant.|Who gets the beginners' prize at the chess club?|highest scoring debutant
The bog restoration project introduced sphagnum to retain rainwater.|Which moss helps the restored wetland hold precipitation?|sphagnum"""

PAIRS = [
    (
        0,
        1,
        "Give the Torven East ventilation threshold alongside the Torven West irrigation allowance.",
    ),
    (
        4,
        5,
        "Distinguish the control voltage on ZT-140/7 from the current limit on ZT-140/8.",
    ),
    (8, 9, "Contrast the archaeological finds at Morra Bluff and Morra Bay."),
    (
        12,
        13,
        "List Fennel Sound's warning pattern and Fennel Shoal's tidal speed limit.",
    ),
    (
        16,
        17,
        "Document both the PX-22 transparency mechanism and the PX-220 palette size.",
    ),
    (
        18,
        19,
        "For MUX/3.1 and MUX/3.2 respectively, report the subscriber limit and reconnect interval.",
    ),
    (
        20,
        21,
        "I need the performance day at Calder Hall plus the instrument deposit at Calder Court.",
    ),
    (
        24,
        25,
        "Identify the dismount location at Fenwick North and the final elevation gain at Fenwick South.",
    ),
    (
        28,
        29,
        "Supply the DT-882 nozzle diameter together with the DT-882A bed temperature.",
    ),
    (32, 35, "What explains the cave pool glow, and where do bats sleep in daylight?"),
]
UNKNOWN = [
    "Who designed the greenhouse at Torven East?",
    "Give the serial number of the first ZT-140/7 sold.",
    "On which date was Morra Bluff excavated?",
    "What radio frequency does the Fennel Sound buoy use?",
    "Who owns the PX-220 patent?",
    "What was the box office revenue from Glass Winter?",
    "Which team won the Fenwick North race in 2013?",
    "What is the warranty period for DT-882A?",
    "How many bats live in the sycamores?",
    "Where was the garnet originally mined?",
]
DISTRACTORS = [
    "Torven Annex {i} uses {n} litres to cool the nursery at dusk.",
    "Aster Dam {i} releases water from reservoir {n} after a storm.",
    "Control unit ZT-{i}/7 draws {n} milliamps while the motor is idle.",
    "The RZ.{i}-B terminal block carries {n} unshielded wires.",
    "Morra Basin trench {i} contained {n} iron fragments above the ash.",
    "Cinder House room {i} displays {n} bird paintings.",
    "The Fennel Inlet tide station {i} signals with {n} long flashes.",
    "Eider Narrows buoy {i} tracks boats within {n} nautical miles.",
    "PX-{i} supports {n} indexed colours in the default image palette.",
    "MUX/{i}.1 drops a feed after {n} milliseconds of silence.",
    "Calder Centre studio {i} rents instruments for {n} crowns per day.",
    "Glass Spring movement {i} lasts {n} seconds with a string orchestra.",
    "Fenwick Heights route {i} crosses {n} stone bridges.",
    "Halcyon Falls permit {i} covers a climbing group of {n}.",
    "The DT-{i} print head has an operating temperature of {n} degrees.",
    "QD:{i} uses a copper shell tested at {n} kPa.",
    "Crystal pond sample {i} contains {n} species of algae.",
    "Volunteer team {i} spent {n} hours on wild animal care.",
    "Concert violin lot {i} was sold with {n} unused strings.",
    "The wetland survey marked {n} trees on transect {i}.",
]


def build_holdout(folder):
    sources = folder / "sources"
    sources.mkdir()
    cases = []
    for i, line in enumerate(RECORDS.splitlines()):
        text, q, answer = line.split("|")
        assert answer in text
        name = hashlib.sha256(text.encode()).hexdigest()[:16] + ".txt"
        (sources / name).write_text(text + "\n")
        category = (
            "semantic"
            if i >= 32
            else "identifier"
            if i // 4 in (1, 4, 7)
            else "similar_names"
        )
        cases.append(
            dict(
                category=category,
                question=q,
                expected=answer,
                evidence=[dict(file=name, line=1, text=text)],
            )
        )
    for a, b, q in PAIRS:
        cases.append(
            dict(
                category="multi",
                question=q,
                expected=[cases[a]["expected"], cases[b]["expected"]],
                evidence=cases[a]["evidence"] + cases[b]["evidence"],
            )
        )
    for q in UNKNOWN:
        cases.append(dict(category="missing", question=q, expected=None, evidence=[]))
    for i in range(960):
        text = DISTRACTORS[i % len(DISTRACTORS)].format(
            i=i + 2000, n=(i * 73) % 179 + 2
        )
        (
            sources / (hashlib.sha256(text.encode()).hexdigest()[:16] + ".txt")
        ).write_text(text + "\n")
    assert len(cases) == 60 and len(list(sources.iterdir())) == 1000
    (folder / "datasets").mkdir()
    (folder / "datasets/starter.jsonl").write_text(
        "".join(
            json.dumps(dict(id=f"new-{i:02}", split="independent", **r)) + "\n"
            for i, r in enumerate(cases)
        )
    )

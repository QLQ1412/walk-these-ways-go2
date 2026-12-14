"""Selector targets in WTW command order: frequency, phase, offset, bound, duty."""

TROT_RUN_THRESHOLD = 1.5

ADAPT_GAITS = {
    "trotting": (3.0, .5, 0., 0., .50),
    "running": (4.0, .5, 0., 0., .40),
    "bounding": (3.0, 0., .5, 0., .50),
    "pronking": (3.0, 0., 0., 0., .50),
    "limping": (2.5, .75, .25, .25, .50),
    "hopping": (4.0, 0., 0., 0., .50),
}

# Match the 600-update Go2 bottom policy's training commands.
PAPER_FREQUENCY_GAITS = {
    **ADAPT_GAITS,
    "trotting": (1. / .4, *ADAPT_GAITS["trotting"][1:]),
    "running": (1. / .3, *ADAPT_GAITS["running"][1:]),
}

WTW_SEVEN_GAITS = {**ADAPT_GAITS, "pacing": (3.0, 0., 0., .5, .5)}
WTW_FOUR_GAITS = {name: WTW_SEVEN_GAITS[name] for name in ("trotting", "running", "pronking", "limping")}

"""Selector targets in WTW command order: frequency, phase, offset, bound, duty."""

ADAPT_GAITS = {
    "trotting": (3.0, .5, 0., 0., .50),
    "running": (4.0, .5, 0., 0., .40),
    "bounding": (3.0, 0., .5, 0., .50),
    "pronking": (3.0, 0., 0., 0., .50),
    "limping": (2.5, .75, .25, .25, .50),
    "hopping": (4.0, 0., 0., 0., .50),
}

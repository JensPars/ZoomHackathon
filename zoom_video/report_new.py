"""'New' badges for the report. Every added result gets a time in ADDED; a badge shows while that time is at or after SINCE. To start a new round,
move SINCE forward and add the new keys."""
SINCE = "2026-12-16 12:50"
ADDED = {
    "speed": "2026-12-16 10:40", "blink": "2026-12-16 10:40", "seek": "2026-12-16 11:20", "plan": "2026-12-16 13:00", "foi": "2026-12-16 13:50", "pooled": "2026-12-16 11:10", "spacetime": "2026-12-16 10:50", "ask": "2026-12-16 09:35", "ask_hr4k": "2026-12-16 10:05", "cascade": "2026-12-16 09:55", "ov2": "2026-12-16 09:00",
    "paths3": "2026-12-16 10:10", "ov2_e2e": "2026-12-16 10:10", "order": "2026-12-16 10:00", "examples": "2026-12-16 10:10", "countqa": "2026-12-16 09:55",
    "hr8k_check": "2026-12-16 09:55", "size2b": "2026-12-16 09:55", "tiled": "2026-12-16 11:00",
}


def new(key):
    return ' <span class="new">New</span>' if ADDED.get(key, "") >= SINCE else ""

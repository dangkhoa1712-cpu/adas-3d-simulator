"""Single time base: laptop monotonic clock (seconds)."""
import time


def now() -> float:
    return time.monotonic()

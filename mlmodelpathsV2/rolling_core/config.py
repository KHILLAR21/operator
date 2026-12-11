"""Original state-machine settings plus a process-local historical window."""

from core.block4_state.config import *  # noqa: F401,F403

# Configure explicitly in each new runner's common module. No fallback to old EWMA.
HISTORY_MINUTES: int | None = None

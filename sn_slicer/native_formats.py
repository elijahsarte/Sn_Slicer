"""Native filename conventions; payload schemas are independent of suffixes."""

JOB_SUFFIX = ".snjob"
STATE_SUFFIX = ".snlog"
REPLAY_SUFFIX = ".snreplay"
PATHS_SUFFIX = ".snpaths"

# Earlier files contain the same JSON, SQLite or ZIP payloads. Preserve their
# original names when opening/resuming them; no migration/rewrite is required.
JOB_SUFFIXES = frozenset((JOB_SUFFIX, ".ffjob"))
STATE_SUFFIXES = frozenset((STATE_SUFFIX, ".fflog"))
REPLAY_SUFFIXES = frozenset((REPLAY_SUFFIX, ".ffreplay"))

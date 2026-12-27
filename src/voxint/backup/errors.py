"""The two ways a backup or restore stops early, mapped to CLI exit codes.

``Refused`` means a check failed before anything was changed (exit 2).
``Failed`` means the operation started and did not finish (exit 1); its
message says what state the data is in. Messages are written for the
operator: plain words, no connection strings, no passwords.
"""


class BackupError(Exception):
    """Base class: ``exit_code`` is what ``voxint backup``/``restore`` return."""

    exit_code = 1


class Refused(BackupError):
    """A check failed before any change was made."""

    exit_code = 2


class Failed(BackupError):
    """The operation started and stopped part way. The message says what changed."""

    exit_code = 1

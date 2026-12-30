"""Exceptions that end a command with a message for the user instead of a traceback."""


class StopRun(Exception):
    """The command cannot go on; the message says what to do about it."""


class UnusableLog(Exception):
    """A blackbox log that lacks the data needed here."""

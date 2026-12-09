class VideoDataError(RuntimeError):
    """Base error for an expected extraction failure."""


class ToolNotFoundError(VideoDataError):
    """Raised when a required executable is unavailable."""


class CommandError(VideoDataError):
    """Raised when an external media/model command fails."""


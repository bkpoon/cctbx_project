"""Error and cancellation types for the chat session.

``CancelToken`` is a thread-safe flag the GUI sets when the user clicks
Stop. The ``AgentSession`` checks it between events, API calls, and
tool dispatches, and a worker that has to wait can wait on it. ``TurnCancelled``
is raised where a cancel ends something that has no result to return: a wait on
the user, the build of a sub-agent, the hashing of the files it is sent to
examine, a sub-agent whose parent's turn is over.
"""

import threading
from dataclasses import dataclass


@dataclass
class AgentEvent:
  """Marker base for events streamed from ``Agent.stream_turn``."""


@dataclass
class AgentError(AgentEvent):
  """Yielded by ``Agent.stream_turn`` on an API / network / auth error.

  ``recoverable=True`` means the UI can offer a retry button (rate limit,
  5xx, network); ``recoverable=False`` is a hard fail (auth, bad request).

  ``kind`` is an optional short classifier (the values produced today are
  ``'auth'``, ``'rate_limited'``, and ``'internal'``) that the GUI can use
  to pick an icon or copy.
  """
  message: str = ""
  recoverable: bool = True
  kind: str = None


def map_httpx_sdk_error(sdk_module, exc):
  """Map an httpx-based SDK exception (openai, anthropic, or portkey) onto an
  AgentError.

  The openai, anthropic, and portkey_ai SDKs share an exception hierarchy in
  which ``AuthenticationError`` / ``RateLimitError`` / ``APIConnectionError`` /
  ``APIStatusError`` are all subclasses of ``APIError``. The chat backends map
  that hierarchy onto ``AgentError`` with one policy, parameterized here by the
  SDK module (each backend supplies its own via ``_error_sdk_module``) so a
  single implementation serves all three:

    AuthenticationError -> recoverable=False, kind="auth"
    RateLimitError      -> recoverable=True,  kind="rate_limited"
    APIConnectionError  -> recoverable=True   ("Network error: ...")
    APIStatusError      -> recoverable=(status_code >= 500) ("API <code>: ...")
    APIError (catch-all)-> recoverable=False  ("API error: ...")

  Anything that is not one of these five SDK types is re-raised, so a non-SDK
  bug is never silently turned into an AgentError.

  Parameters
  ----------
  sdk_module : module
      The provider SDK (``openai``, ``anthropic``, or ``portkey_ai``) supplying
      the exception classes the isinstance ladder tests against.
  exc : Exception
      The exception raised by the SDK call.

  Returns
  -------
  AgentError
      The mapped event.

  Raises
  ------
  Exception
      ``exc`` itself, when it matches none of the five SDK types.
  """
  if isinstance(exc, sdk_module.AuthenticationError):
    return AgentError(message=str(exc), recoverable=False, kind="auth")
  if isinstance(exc, sdk_module.RateLimitError):
    return AgentError(message=str(exc), recoverable=True, kind="rate_limited")
  if isinstance(exc, sdk_module.APIConnectionError):
    return AgentError(message="Network error: %s" % exc, recoverable=True)
  if isinstance(exc, sdk_module.APIStatusError):
    code = getattr(exc, "status_code", 0)
    return AgentError(message="API %s: %s" % (code, exc),
                      recoverable=(code >= 500))
  if isinstance(exc, sdk_module.APIError):
    return AgentError(message="API error: %s" % exc, recoverable=False)
  raise exc


class CancelToken:
  """Thread-safe boolean flag.

  Set by the GUI's Stop handler; checked by the worker thread between
  events and tool dispatches. Setting it wakes the threads that wait on the
  token itself, in ``wait``, and no other: ``Turn.request_cancel`` wakes the
  rest, by also cancelling the approvals and questions the turn waits on and by
  running its cancel hooks.
  """

  def __init__(self):
    self._event = threading.Event()

  def set(self):
    self._event.set()

  def is_set(self):
    return self._event.is_set()

  def wait(self, timeout):
    """Block until the token is set or ``timeout`` seconds have passed.

    Parameters
    ----------
    timeout : float
        In seconds.

    Returns
    -------
    bool
        Whether the token is set.
    """
    return self._event.wait(timeout)


class TurnCancelled(Exception):
  """Raised when a cancel ends something that has no result to return.

  - The wait for an approval or an answer: ``AgentSession._await_approval``
    and ``_await_question_answer``, when the turn cancels what they wait on.
  - The build of a sub-agent: the ``build_child`` factory, when it finds the
    child's turn cancelled. What it had opened is released on a thread of
    that turn, which may still be at it when this reaches the caller.
  - The hashing of the files a sub-agent is sent to examine:
    ``subagent.digest_subject_paths``. ``run_child`` catches it. Before the
    child runs, the child's record then names no file. After it, in the
    hashing for the note on its result, the record is stored as it is and
    the note is left out.
  - ``subagent.run_child``, for a child whose parent's turn is over: its
    result is dropped. A child that was only cancelled returns its partial
    record.

  ``AgentSession._dispatch_and_build_results`` catches it, answers the tool
  call as cancelled and lets the turn end cleanly. The SDK-backed agent does
  the same in the body of its ``run_subagent`` tool.
  """

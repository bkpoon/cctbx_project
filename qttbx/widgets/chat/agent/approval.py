"""Where a tool approval is asked for and answered.

One ``ApprovalCoordinator`` stands between the user interface and whoever
needs an approval: ``AgentSession`` (the API backends, which block a worker
thread on ``future.result()``) and ``ClaudeAgent`` (the SDK backend, whose
async ``_on_can_use_tool`` does ``await asyncio.wrap_future(future)``). It
keeps no request itself. Each one is filed under the ``Turn`` attached at the
time (``turn.Turn.open_interaction``), and an answer is looked up there, so a
cancel or the end of that turn wakes whoever waits, and an answer to a turn
that is over is dropped. Callers supply only how to *emit* a request to the
UI.

No Qt, no I/O. ``concurrent.futures.Future`` serves both a blocking
``.result()`` (worker thread) and ``asyncio.wrap_future`` (event loop).
"""

import concurrent.futures


class ApprovalCoordinator:
  """Routes tool approvals to the turn that is attached.

  A session attaches each turn it runs. A turn is ended by whoever made it, or
  with the turn that launched it, and never from here. Until the first
  ``attach`` there is nowhere to file a request, and the coordinator answers
  as it does on a turn that is over: a new request is refused, and none is
  known.
  """

  def __init__(self):
    self._turn = None                    # until the first attach

  def attach(self, turn):
    """File requests under ``turn`` from now on.

    Requests of the turn attached before stay with that turn, which wakes
    their waiters when it is cancelled or closed.

    Parameters
    ----------
    turn : Turn
    """
    self._turn = turn

  def open(self, req, emit, tool_name=None):
    """Register ``req``, surface it via ``emit``, and return the future the
    caller waits on in its own idiom.

    Both are one step under the turn's lock, so a cancel cannot fall between
    them and leave a card that nothing disables. ``emit`` must therefore not
    block (the session queues a Qt signal, claude_agent puts on a queue).

    Parameters
    ----------
    req : ToolApprovalRequest
        The request to surface; ``req.request_id`` identifies it.
    emit : callable
        ``emit(req)`` pushes the request toward the UI (the session passes its
        turn's ``emit``; claude_agent passes its turn state's ``emit``).
    tool_name : str, optional
        What ``tool_name_of`` is to answer for this request. Not given by a
        backend that records its remembered choices itself.

    Returns
    -------
    concurrent.futures.Future
        Resolves to a ``ToolApprovalResponse`` on ``submit``; is cancelled
        when the turn is cancelled or closed. If the turn is not running (a
        Stop already reached it, or it is over), or none was attached yet, the
        future is already cancelled and ``emit`` was not called -- no card is
        surfaced.
    """
    if self._turn is None:
      refused = concurrent.futures.Future()
      refused.cancel()
      return refused
    return self._turn.open_interaction(
      req.request_id, lambda: emit(req), note=tool_name)

  def submit(self, response):
    """Resolve the future for ``response.request_id``.

    Parameters
    ----------
    response : ToolApprovalResponse
        The user's decision; ``response.request_id`` says which request it
        answers.

    Returns
    -------
    bool
        ``True`` if it matched a request pending on the attached turn;
        ``False`` for an unknown id or a click on the card of a turn that was
        cancelled or is over, which is discarded, never misapplied, and before
        the first ``attach``.
    """
    if self._turn is None:
      return False
    return self._turn.resolve_interaction(response.request_id, response)

  def owns(self, request_id):
    """Whether ``request_id`` is pending on the attached turn.

    Parameters
    ----------
    request_id : str

    Returns
    -------
    bool
        ``False`` for an unknown id, for one already answered or cancelled,
        for a request of another turn, and before the first ``attach``.
    """
    if self._turn is None:
      return False
    return self._turn.owns_interaction(request_id)

  def tool_name_of(self, request_id):
    """The tool name given to ``open`` for a request of the attached turn.

    It is kept while the turn is cancelling, so that a click that races a
    cancel can still record "always allow".

    Returns
    -------
    str or None
        ``None`` once the turn is closed, for a request of another turn, for
        one opened without a name, and before the first ``attach``.
    """
    if self._turn is None:
      return None
    return self._turn.interaction_note(request_id)

  def record_denial(self, tool_name, reason=""):
    """Note that ``tool_name`` was refused WITHOUT an approval being surfaced.

    A policy ``deny`` is settled by ``AgentSession`` before any request is
    opened, and a backend that owns its own permission layer (claude_agent's SDK
    callback) never opens one either -- so a coordinator that learns of
    denials only through ``open`` sees a subset that can be empty even when
    every tool the turn tried was refused. This is where the rest arrive, so
    the coordinator stays the single account of what was denied.

    A no-op here, since a depth-0 session's denials are already visible to the
    user who caused them; ``subagent._HeadlessApprovals`` overrides it, because
    a child's are visible to nobody and are what tells a review that measured
    nothing from one that found nothing.

    Parameters
    ----------
    tool_name : str
        The tool that was refused.
    reason : str, optional
        Short why, for a subclass that reports it.
    """

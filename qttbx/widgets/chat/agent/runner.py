"""Wrap ``AgentSession`` to emit Qt signals on the GUI thread.

The runner owns:

- the ``AgentSession`` (no Qt dependency itself)
- a worker ``QThread`` that runs ``session.run_turn``
- the ``Turn`` of the request in flight, which it makes, keeps and settles:
  its worker makes the final commit before it reports that it has finished

A turn's events go to the signal of its own worker, and its approvals and
questions wait on the turn itself. So Stop is a cancel request on the turn, and
an event or a click that comes after the turn is over is dropped there.
"""

import sys
import threading
import time
import traceback

from qttbx.qt import QtCore

from qttbx.widgets.chat.agent.errors import AgentError
from qttbx.widgets.chat.agent.events import (
  AskUserQuestionRequested, ImageEmitted, ServerToolResult,
  ServerToolUsed, TextDelta, Thinking,
  ToolResultObserved, ToolResultsBatched,
  ToolUseRequested, TurnDone)
from qttbx.widgets.chat.agent.tools import ToolApprovalRequest
from qttbx.widgets.chat.agent.turn import (
  FAILED, KIND_ABANDONED, KIND_CRASHED, SETTLED, TurnOutcome, slot_for)


# Threads whose worker had not returned when their runner was shut down, kept
# with their workers until they finish: a QThread destroyed while it is still
# running aborts the process.
_left_running = []

# The longest single call of a wait in ``shutdown``, in milliseconds. Python
# raises an interrupt (Ctrl-C) between two calls: ``QThread.wait`` returns
# first, and so does the join of a thread on Windows.
_WAIT_STEP_MS = 100


def _wait(step, left_ms):
  """Wait, in short steps, until what is waited for has come or no time is
  left.

  Parameters
  ----------
  step : callable
      ``step(ms)`` waits for at most ``ms`` milliseconds and returns whether
      it has come. Called at least once, with 0 if there is no time.
  left_ms : callable
      ``left_ms()`` is the time that is left, in milliseconds.

  Returns
  -------
  BaseException or None
      What was raised in the wait and ended it: the ``KeyboardInterrupt`` of a
      Ctrl-C. The caller raises it once it has done the rest of its work.
  """
  try:
    while True:
      left = left_ms()
      if step(min(left, _WAIT_STEP_MS)) or not left:
        return None
  except BaseException as exc:
    return exc


def say_at_close(meta, what, log):
  """Say what went wrong with a conversation as its window closed.

  There is no window left to show it in, so it goes to the session log and to
  stderr: to each in one line, which names the conversation.

  Parameters
  ----------
  meta : ConversationMeta
      The conversation's.
  what : str
      What went wrong, with the text of the error.
  log : file-like
      The session log.
  """
  line = "chat: conversation %r (%s): %s" % (
    meta.title, meta.id, " ".join(what.split()))
  for stream in (log, sys.stderr):
    try:
      if stream is not None:             # a GUI process may have no stderr
        print(line, file=stream)
    except Exception:
      pass                               # closed: the other one is left


def _settle(turn, meta, log):
  """Settle the turn of a runner that is being shut down, on a thread of its
  own, and say so if the commit of a turn that was given up on failed.

  Any other turn was committed by its worker, and the window that closes looks
  at the result."""
  if turn.settle() == FAILED and turn.outcome.kind == KIND_ABANDONED:
    say_at_close(meta, "the last turn was not saved: %s" % turn.settle_error,
                 log)


class _Worker(QtCore.QObject):
  """Run a turn on a worker QThread and re-emit its events as Qt signals.

  Lives on a worker ``QThread``. Runs ``session.run_turn`` with a turn whose
  sink is this worker's ``agent_event`` signal, then emits ``finished``.

  Notes
  -----
  The signal is named ``agent_event`` (not ``event``) to avoid shadowing
  ``QObject.event(QEvent)`` — PySide2 emits a spurious ``TypeError: native
  Qt signal is not callable`` from C++ when a Signal shares the name of an
  inherited slot, even when ``emit()`` succeeds.

  Parameters
  ----------
  session : AgentSession
      Session whose ``run_turn`` this worker drives.
  user_message : Message
      User message passed to ``run_turn`` for the turn.
  done : threading.Event
      Set as the last thing ``run`` does, after ``finished`` was emitted. It
      is what ``QtAgentRunner.wait_for_idle`` waits on: the thread itself keeps
      running its event loop until a slot on the GUI thread quits it.

  Attributes
  ----------
  turn : Turn
      The turn, set by the runner before ``run``: it is made with this
      worker's signal as its sink. The worker settles it.
  """

  agent_event = QtCore.Signal(object)
  finished = QtCore.Signal()

  def __init__(self, session, user_message, done):
    super().__init__()
    self.session = session
    self.user_message = user_message
    self.turn = None
    self.done = done

  @QtCore.Slot()
  def run(self):
    """Drive the turn on the worker thread, make its final commit, and emit
    ``finished`` at the end.

    The commit is made here and not by the slot that handles ``finished``,
    which runs on the GUI thread: a replace that stalled there would keep the
    window from processing anything, its own close included. A worker that
    has returned has therefore settled its turn, whatever left ``run_turn``: a
    SystemExit out of a tool is a crash of the turn too, and a turn that is
    not settled would leave the agent in use for good.
    """
    turn = self.turn
    try:
      try:
        self.session.run_turn(self.user_message, turn=turn)
      except BaseException as exc:
        if turn.outcome is None:
          # run_turn never started the turn (the agent had a live worker):
          # close it here, with nothing to commit.
          turn.bind(committable=False)
          turn.close(TurnOutcome(kind=KIND_CRASHED,
                                 error=str(exc) or type(exc).__name__))
        # Last-ditch: surface unexpected exceptions as an AgentError event
        # so the GUI sees them instead of crashing the worker silently. Not
        # for a turn the driver gave up on: its window has moved on.
        if turn.outcome.kind == KIND_CRASHED:
          # "SystemExit(3)" says what happened; its text alone, "3", does not.
          said = exc if isinstance(exc, Exception) else repr(exc)
          self.agent_event.emit(AgentError(
            message="Worker crash: %s" % said,
            recoverable=False, kind="internal"))
        # The traceback is printed to the session log via session.log.
        try:
          print(traceback.format_exc(), file=self.session.log)
        except Exception:
          pass
      try:
        # What became of a turn the driver gave up on is said by shutdown.
        if turn.settle() == FAILED and turn.outcome.kind != KIND_ABANDONED:
          print("chat: the turn's final save failed: %s" % turn.settle_error,
                file=self.session.log)
      except Exception:
        pass
    finally:
      try:
        slot_for(self.session.agent).free(turn)
        self.finished.emit()
      finally:
        self.done.set()


class QtAgentRunner(QtCore.QObject):
  """GUI-side wrapper for ``AgentSession``.

  Re-emits session events as Qt signals on the GUI thread. One runner per
  ``ChatWindow``, reused across turns. Only one turn may run at a time;
  ``start_turn`` while busy is a no-op (returns ``False``).

  Parameters
  ----------
  session : AgentSession
      Session this runner drives and forwards events from.
  parent : QtCore.QObject, optional
      Qt parent object.

  Notes
  -----
  Signals (all GUI-thread):

  - ``text_delta(str)``
  - ``thinking_delta(str)``
  - ``tool_use_requested(object)`` — ``ToolUseRequested`` or
    ``ToolApprovalRequest``
  - ``tool_results_batched(object)`` — ``ToolResultsBatched``
  - ``tool_result_observed(object)`` — ``ToolResultObserved``
  - ``server_tool_used(object)`` — ``ServerToolUsed``
  - ``server_tool_result(object)`` — ``ServerToolResult``
  - ``image_emitted(object)``
  - ``ask_user_question_requested(object)`` — ``AskUserQuestionRequested``
  - ``turn_done(object)`` — the full ``TurnDone`` event; carries
    ``stop_reason`` and the canonical ``finish`` (the window routes
    iteration-boundary vs terminal on ``finish``)
  - ``error(str, bool, str)`` — message, recoverable, kind
  - ``idle()`` — the turn's worker/thread have been torn down and
    ``is_busy()`` is False again. Emitted once per turn, after the turn's
    terminal event (``turn_done`` / ``error``); a slot may synchronously
    start the next turn. ``shutdown()`` does NOT emit it (teardown callers
    manage their own state).

  Thread affinity: ``start_turn``, ``cancel``, ``submit_approval``,
  ``submit_question_answer``, and ``shutdown`` must be called from the GUI
  thread; they touch ``_thread`` / ``_worker`` / ``_turn`` which are
  GUI-thread-owned. ``wait_for_idle`` touches none of them: it waits on the
  current turn's event, and is meant for the GUI thread too.
  """

  text_delta = QtCore.Signal(str)
  thinking_delta = QtCore.Signal(str)
  tool_use_requested = QtCore.Signal(object)
  tool_results_batched = QtCore.Signal(object)
  tool_result_observed = QtCore.Signal(object)
  server_tool_used = QtCore.Signal(object)
  server_tool_result = QtCore.Signal(object)
  image_emitted = QtCore.Signal(object)
  ask_user_question_requested = QtCore.Signal(object)
  turn_done = QtCore.Signal(object)
  error = QtCore.Signal(str, bool, str)
  idle = QtCore.Signal()

  def __init__(self, session, parent=None):
    super().__init__(parent)
    self.session = session
    self._thread = None
    self._worker = None
    # The turn in flight, or the last one run; None until a turn was started.
    self._turn = None
    # Set when the current (or last) turn's worker has returned; None until a
    # turn has been started. See wait_for_idle.
    self._worker_done = None

  # ---- public API ----------------------------------------------------------

  @property
  def turn(self):
    """The turn in flight, or the last one run. Its ``outcome`` and
    ``settle_result`` are what the owner of the turn's end reads on ``idle``."""
    return self._turn

  def agent_ready(self):
    """Whether a turn may start on this runner's agent: no worker is live on
    it -- this runner's, or that of another runner around the same agent --
    and its newest turn is settled."""
    return slot_for(self.session.agent).ready()

  def start_turn(self, user_message):
    """Kick off a new turn on the worker thread.

    Must be called from the GUI thread.

    Parameters
    ----------
    user_message : Message
        User message to run the turn with.

    Returns
    -------
    bool
        ``True`` if the turn was started, ``False`` if one is already
        running or the agent is not ready for one.
    """
    if self.is_busy() or not self.agent_ready():
      return False
    self._worker_done = threading.Event()         # a fresh one for each turn
    self._worker = _Worker(self.session, user_message, self._worker_done)
    # Its events go through the worker's signal, queued to the GUI thread. The
    # session's own on_event is left as the caller set it.
    self._turn = self._worker.turn = self.session.new_turn(
      sink=self._worker.agent_event.emit)
    self._thread = QtCore.QThread()
    self._worker.moveToThread(self._thread)
    self._thread.started.connect(self._worker.run)
    self._worker.agent_event.connect(self._dispatch_event)
    self._worker.finished.connect(self._on_worker_finished)
    self._thread.start()
    return True

  def cancel(self, reason="stop"):
    """Cancel the in-flight turn.

    Asks the turn for a cancel, which sets its token, wakes a worker that
    waits on an approval or a question, and runs its cancel hooks. If the
    worker has already returned, the turn's outcome stands; the cancel is
    kept on it as a veto until the outcome is taken
    (``Turn.take_disposition``), and changes nothing after that. The next turn
    is never affected. No-op before the first turn. Must be called from the
    GUI thread.

    Parameters
    ----------
    reason : str, optional
        Why, for the turn's worker (``Turn.cancel_reasons``) and its outcome,
        which keeps the first one. ``"stop"`` is the Stop button. ``"close"``
        is for a caller that shuts the runner down next, also after a Stop
        that has not ended the turn yet: a backend can then leave out a wait,
        as ``claude_agent`` does for a sub-agent that is still running. It
        does not promise that the turn ends within ``shutdown``'s timeout.
    """
    if self._turn is not None:
      self._turn.request_cancel(reason)

  def submit_approval(self, response):
    """Route a ``ToolApprovalResponse`` from the GUI to whoever asked.

    First persists any remember='tool' choice on the GUI thread --
    ``session.record_approval_remember`` (API backends) and
    ``agent.submit_approval`` (claude_agent) -- BEFORE resolving, so a click
    that races a cancel still records "always allow". Then resolves the
    decision through the session's ApprovalCoordinator.

    The turn that asked decides what the click still counts for. While it is
    cancelling, "always allow" is recorded and the decision is dropped; once
    it is closed, both are. Only the agent's own recording is held back here
    when no turn is running. ``agent.submit_approval`` returns False for every
    backend, so the coordinator is always the resolver.

    A ``deny_and_stop`` cancels the turn in flight only if it answered a
    request of that turn: a stop on a card of an earlier turn must not cancel
    an unrelated later one. Before the first turn nothing is done at all.

    Must be called from the GUI thread.

    Parameters
    ----------
    response : ToolApprovalResponse
        The user's approval decision to route.
    """
    if self._turn is None:
      return
    self.session.record_approval_remember(response)
    if self.is_busy():
      self.session.agent.submit_approval(response)
    handled = self.session.approvals.submit(response)
    if handled and response.decision == "deny_and_stop":
      self._turn.request_cancel("deny_and_stop")

  def submit_question_answer(self, request_id, answers):
    """Route the user's answers to whoever asked the question.

    Tries ``agent.submit_question_answer`` first: the claude_agent backend
    runs its own loop and owns its own ask-user futures, so it resolves
    them itself. The API backends inherit the ``Agent`` base default
    (returns ``False``) and so fall through to the session's
    ``submit_question_answer``, which answers a ``phenix_ask_user_question``
    waiting on the current turn. Every backend exposes the ``Agent`` contract
    (the API backends subclass it; claude_agent duck-types it), so the method
    is always present (a direct call, mirroring ``submit_approval`` above).

    Must be called from the GUI thread.

    Parameters
    ----------
    request_id : str
        Identifier of the in-flight ``AskUserQuestionRequested``.
    answers : object
        The user's answers to forward.

    Returns
    -------
    bool
        ``True`` if either the agent or the session owned and handled the
        request, ``False`` otherwise (the turn that asked is over, or the
        question was already answered).
    """
    if self.session.agent.submit_question_answer(request_id, answers):
      return True
    return self.session.submit_question_answer(request_id, answers)

  def is_busy(self):
    return self._thread is not None and self._thread.isRunning()

  def wait_for_idle(self, timeout_ms=5000):
    """Block until the current turn's worker has returned.

    It promises only that: the worker's ``run`` is over, so nothing more will
    come from the turn. It does not promise that the runner can take another
    turn. The worker's thread is torn down by ``_on_worker_finished``, a slot
    queued to the GUI thread, so until events are processed ``is_busy()`` is
    still true and ``start_turn`` returns ``False``; readiness is the ``idle``
    signal. Waiting on the thread instead, as this once did, cannot work from
    the GUI thread: the slot that quits the thread's event loop is queued to
    the thread that is blocked in the wait, so every call ran out its timeout.

    The chat window's teardown does not call this; it calls ``shutdown``,
    which also joins the thread. This is for a caller that only needs the
    turn to be over, such as a test.

    Parameters
    ----------
    timeout_ms : int, optional
        Maximum time to wait, in milliseconds.

    Returns
    -------
    bool
        ``True`` if the worker has returned, or no turn was ever started;
        ``False`` if the timeout ran out first.
    """
    done = self._worker_done
    if done is None:
      return True
    return done.wait(timeout_ms / 1000.0)

  def shutdown(self, timeout_ms=2000, deadline_ms=None):
    """Synchronously stop the worker thread from the GUI thread, and close
    out its turn.

    ``wait_for_idle`` waits for the worker to return and leaves the thread
    running: its ``exec()`` loop is quit by the queued ``_on_worker_finished``
    slot, which cannot run while the GUI thread is blocked. This quits the
    thread's event loop itself, then joins it, for at most ``timeout_ms``.
    Call it on teardown (``closeEvent`` / conversation switch, after
    ``cancel()``). Idempotent; must be called from the GUI thread.

    It emits no ``idle``, also when the worker has returned and its
    completion is still queued. What happens to the turn is decided by
    whether the worker has returned and by the turn's state:

    - *Returned.* The turn is settled. The close is recorded on it as a veto,
      for whoever decides what follows; nothing is committed again.
    - *Still in the commit.* The outcome is frozen, so there is nothing to
      abandon. The close is recorded as a veto, and the commit is waited for
      until the deadline and then left behind.
    - *Still in* ``run_turn``. The turn is abandoned, which closes it with
      what had arrived, and that is committed -- off this thread, and waited
      for until the same deadline. If the commit fails, the session log and
      stderr say so, also when that is after this has returned.

    A turn whose state is still ``closed`` when this returns has a commit that
    was left behind.

    If closing the turn raises -- one of its children did not close -- the
    error is said in the same way and all of the above is done.

    A thread whose worker has not returned is not destroyed (that would
    abort the process); it is kept until it finishes.

    An interrupt (Ctrl-C) that arrives in one of the waits ends that wait, as
    if its time had run out, and is raised at the end, when all of the above is
    done: the turn is closed, its commit made or left behind, and the runner
    is down, as after a call that returns.

    Parameters
    ----------
    timeout_ms : int, optional
        How long the worker has to return before its turn, if it has not
        closed that by then, is abandoned.
    deadline_ms : int, optional
        How long this may take in all, counted from the call, with the turn's
        commit. Twice ``timeout_ms`` if it is not given.

    Raises
    ------
    KeyboardInterrupt
        If one arrived in a wait; the last one, if there were several.
    """
    thread = self._thread
    if thread is None:
      return
    began = time.monotonic()
    if deadline_ms is None:
      deadline_ms = 2 * timeout_ms

    def left_ms(bound=deadline_ms):
      return max(0, int(bound - 1000 * (time.monotonic() - began)))

    worker = self._worker
    turn = self._turn
    thread.quit()               # ask the thread's exec() loop to exit
    # Then join it (bounded).
    interrupt = _wait(thread.wait,
                      lambda: left_ms(min(timeout_ms, deadline_ms)))
    if turn is not None:
      meta, log = self.session.conv.meta, self.session.log
      # One call covers the three cases: a turn the worker has closed keeps
      # its frozen outcome and takes the close as a veto; one it has not is
      # closed here, as abandoned.
      try:
        turn.abandon("close")
      except BaseException as exc:
        # The turn is closed by then and can be settled. An interrupt is no
        # reason to lose it either.
        said = str(exc) if isinstance(exc, Exception) else ""
        say_at_close(meta, "closing the last turn failed: %s"
                     % (said or repr(exc)), log)
      if turn.state != SETTLED or turn.outcome.kind == KIND_ABANDONED:
        # The commit -- the worker's own, still in progress, or the one an
        # abandoned turn still needs -- is not made on this thread, and is
        # waited for until the deadline. An abandoned turn that is settled
        # already (its worker has just returned) still has its result looked
        # at.
        settling = threading.Thread(target=_settle, args=(turn, meta, log),
                                    daemon=True, name="chat-settle")
        settling.start()

        def settled(ms):
          settling.join(ms / 1000.0)
          return not settling.is_alive()

        interrupt = _wait(settled, left_ms) or interrupt
      if turn.state == SETTLED and turn.outcome.kind != KIND_ABANDONED:
        # The worker closed its turn and the commit is done: it has nothing
        # left to do but return. Its thread is to be down when the program
        # ends, not a moment later.
        interrupt = _wait(thread.wait, left_ms) or interrupt
    if thread.isRunning():
      kept = (thread, worker)
      _left_running.append(kept)

      def _forget():
        try:
          _left_running.remove(kept)
        except ValueError:
          pass

      thread.finished.connect(_forget)
      thread.finished.connect(thread.deleteLater)
    else:
      thread.deleteLater()
      if worker is not None:
        worker.deleteLater()
    self._thread = None
    self._worker = None
    if interrupt is not None:
      raise interrupt

  # ---- event routing -------------------------------------------------------

  def _dispatch_event(self, ev):
    if isinstance(ev, TextDelta):
      self.text_delta.emit(ev.text)
    elif isinstance(ev, Thinking):
      self.thinking_delta.emit(ev.text)
    elif isinstance(ev, ToolApprovalRequest):
      self.tool_use_requested.emit(ev)
    elif isinstance(ev, ToolUseRequested):
      self.tool_use_requested.emit(ev)
    elif isinstance(ev, ToolResultsBatched):
      self.tool_results_batched.emit(ev)
    elif isinstance(ev, ToolResultObserved):
      self.tool_result_observed.emit(ev)
    elif isinstance(ev, ServerToolUsed):
      self.server_tool_used.emit(ev)
    elif isinstance(ev, ServerToolResult):
      self.server_tool_result.emit(ev)
    elif isinstance(ev, ImageEmitted):
      self.image_emitted.emit(ev)
    elif isinstance(ev, AskUserQuestionRequested):
      self.ask_user_question_requested.emit(ev)
    elif isinstance(ev, TurnDone):
      self.turn_done.emit(ev)
    elif isinstance(ev, AgentError):
      self.error.emit(ev.message, ev.recoverable, ev.kind or "")

  def _on_worker_finished(self):
    """Tear down the finished worker/thread.

    Runs on the GUI thread when the turn's worker emits ``finished``. The next
    turn cannot start until this slot clears ``is_busy()``.

    A completion that arrives after ``shutdown`` has already torn its worker
    down -- or from an earlier worker than the one in flight -- changes
    nothing and announces nothing.
    """
    sender = self.sender()
    if self._worker is None or (
        sender is not None and sender is not self._worker):
      return
    if self._thread is not None:
      self._thread.quit()
      self._thread.wait()
      self._thread.deleteLater()
    if self._worker is not None:
      self._worker.deleteLater()
    self._thread = None
    self._worker = None
    # Announce end-of-turn teardown LAST -- is_busy() is False, so a slot may
    # synchronously start the next turn (the chat window fires its deferred
    # auth retry from here instead of polling is_busy() on a timer).
    self.idle.emit()

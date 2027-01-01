"""The lifetime of one turn.

A ``Turn`` owns what belongs to one request from the user: its cancel token,
where its events go, its in-progress reply and newest resumable snapshot, its
interactions (the requests a worker waits on until the user answers: a tool
approval, a question), its children (the turns it launched), its threads and
its outcome. Whatever a worker does on a turn's behalf goes through the turn,
so anything that arrives after the turn is over -- an event, a transcript
change, a save, an answer -- publishes nothing, with no guard needed at the
next turn's start.

A turn moves through four states in this order and never backward;
``cancelling`` may be skipped::

    running -> cancelling -> closed -> settled

``running``
    Events, transcript changes, autosaves and interactions are accepted.
``cancelling``
    The driver asked for a cancel. Events, transcript changes and autosaves
    that still arrive are accepted; the cancel hooks have run, and the
    children were cancelled for the same reason. The pending interactions were
    cancelled and a new one is refused, but the notes of those already issued
    can still be read.
``closed``
    The worker completed, or the driver abandoned a worker that has not
    returned. The outcome and the newest snapshot are frozen, once. Nothing
    from the worker is accepted any more. Interactions still pending are
    cancelled, and the notes are dropped. The children that are still open are
    closed too, as abandoned: nothing takes what they would deliver.
``settled``
    The one final commit was made, it failed, or there was none to make.

A child is a turn that another one launched, for a sub-agent. It has a token,
hooks, threads and an outcome of its own, and its ``conv_id`` is that of its
parent, where its record is kept; it has no commit to make. The cancel and the
close of a parent reach its children; those of a child do not reach its
parent. A child whose parent is over is ``orphaned``: there is nobody left to
deliver to.

Whether the work a turn started has come back is a separate fact, ``drained``,
and not a state: a turn is closed for a moment before its worker returns on
every turn, and after an abandonment for as long as the worker stays away. A
thread that releases what the turn held may outlive it in the same way, and so
may a child: a turn is not drained before its children are.

A turn that was stopped may still wait for its children. A driver that has no
more time for that hurries the turn (``Turn.hurry``), which ends such a wait
wherever it is made (``Turn.on_hurry``), and no other. The turn then ends by
itself, with the outcome that it states, and need not be given up on. That
changes no state and asks for no cancel.

Pure Python: no Qt, and no file I/O under the turn's lock. No thread holds the
locks of two turns at once, in either direction between parent and child.
"""

import concurrent.futures
import threading
import uuid
from dataclasses import dataclass

from qttbx.widgets.chat.agent.errors import CancelToken


RUNNING = "running"
CANCELLING = "cancelling"
CLOSED = "closed"
SETTLED = "settled"

# The result of settling.
COMMITTED = "committed"            # the frozen snapshot is persisted
FAILED = "failed"                  # there was one to persist; it is not
NOT_APPLICABLE = "not_applicable"  # there is nothing to commit

# How a turn ended (``TurnOutcome.kind``).
KIND_FINISHED = "finished"                    # a terminal event arrived
KIND_CANCELLED = "cancelled"                  # a session cancel short-circuit
KIND_TURN_CAP = "turn_cap"                    # the session's cap, before dispatch
KIND_PROVIDER_ERROR = "provider_error"        # an error and no terminal event
KIND_NO_TERMINAL_EVENT = "no_terminal_event"  # a response ended with neither
KIND_CRASHED = "crashed"                      # an exception escaped the session
KIND_ABANDONED = "abandoned"                  # the worker was given up on
OUTCOME_KINDS = (
  KIND_FINISHED, KIND_CANCELLED, KIND_TURN_CAP, KIND_PROVIDER_ERROR,
  KIND_NO_TERMINAL_EVENT, KIND_CRASHED, KIND_ABANDONED)

#: Why a driver may give up on a worker that has not returned. Each is a way
#: out of the program; nowhere else does a driver abandon a turn.
ABANDON_REASONS = ("timeout", "interrupt", "close")

# Why a turn is closed as abandoned with no driver asking: its parent is over.
_PARENT = "parent"

_SLOT_ATTRIBUTE = "_turn_slot"

# One condition for every turn's drain state: a child draining can drain its
# parent, so the two are decided together.
_drain = threading.Condition()
_undrained = set()
_slots_lock = threading.Lock()
_slots_elsewhere = {}              # id(agent) -> (agent, slot); see slot_for


@dataclass
class TurnOutcome:
  """How a turn ended, stated once by whoever closed it.

  Attributes
  ----------
  kind : str
      One of ``OUTCOME_KINDS``.
  finish : str
      The canonical ``TurnDone.finish`` of the terminal event, for
      ``finished``.
  error : str
      The provider's message for ``provider_error``; for ``abandoned``, one of
      ``ABANDON_REASONS``, or ``"parent"`` for a child whose parent closed
      first.
  late_error : str
      A recoverable error that arrived after a clean terminal event. The turn
      stays ``finished``.
  driver_cancel : str
      The reason the driver gave when it asked for a cancel, or ``""``. A
      child gets the reason of its parent's cancel, or ``"parent"`` when the
      parent's close reached it first: no cancel was asked of the parent, the
      parent was already closed when the child was made, or another thread
      closed the parent before its cancel had got to the child. Once it is set
      the driver's cancel decides the disposition, whatever the worker
      delivered afterward. It is the one field that can still be set after the
      outcome is frozen (a cancel that arrives then is a veto).
  rounds : int
      The number of model responses the turn used.
  """
  kind: str = ""
  finish: str = ""
  error: str = ""
  late_error: str = ""
  driver_cancel: str = ""
  rounds: int = 0


class _Hook:
  """Handle for one registered hook, of a cancel or of a hurry. ``where`` is
  the name of the turn's list that it is put in."""

  def __init__(self, turn, where, fn):
    self._turn = turn
    self._where = where
    self._fn = fn

  def remove(self):
    """Drop the hook: its resource was released normally, or the wait that it
    ends is over. Harmless when a cancel has already run the hook, or when it
    was already removed."""
    with self._turn._lock:
      try:
        getattr(self._turn, self._where).remove(self)
      except ValueError:
        pass

  def _run(self):
    # A hook only signals. One that fails must not strand the others, or the
    # cancel or the hurry that called it.
    try:
      self._fn()
    except Exception:
      pass


class Turn:
  """One request from the user, from its start to its final commit.

  Parameters
  ----------
  conv_id : str
      The conversation the turn belongs to.
  cancel : CancelToken, optional
      The token to use. One is made when none is given.
  parent : Turn, optional
      The turn that launched this one. A cancel of the parent cancels the
      child, and the close of the parent closes it as abandoned. A child made
      under a parent that is cancelling starts cancelled, and one made under a
      parent that is over starts closed.

  Attributes
  ----------
  id : str
  cancel : CancelToken
  state : str
      ``running``, ``cancelling``, ``closed`` or ``settled``.
  cancel_reason : str
      Why the turn was cancelled: the reason of the first cancel, ``""``
      before any. For whoever asks while the turn winds down, when there is no
      outcome yet that would say it. A cancel that comes once the turn is
      closed is a veto, and is on ``outcome.driver_cancel`` alone.
  cancel_reasons : tuple of str
      Every reason a cancel was asked for before the turn closed, in the order
      they came, each once: a Stop, and then the close of the window, say. The
      first is ``cancel_reason``. A record only. No worker goes by it: each
      winds down in the same way whatever it was cancelled for, and however
      often.
  outcome : TurnOutcome or None
      Set by the first ``close``.
  settle_result : str or None
      ``committed``, ``failed`` or ``not_applicable``, once settled.
  settle_error : str
      Why the commit failed, for ``failed``: the error, or the reason storage
      gives for refusing it. What to do about it is not said, since that
      depends on the driver.
  orphaned : bool
      Whether the turn has a parent and that parent is closed or settled.
  drained : bool
      Whether the turn's worker, its threads and its children have returned.
  lease : object or None
      What the turn presents to storage with every write.
  reply : object or None
      Kept for whoever runs the turn (the session's record of the reply in
      progress). Changed only under the turn's lock.
  resume_point : tuple or None
      What a session-based backend wants recorded as the conversation's
      resume id: ``None`` to leave it, ``(value,)`` to set it (``(None,)``
      clears it). Applied by ``settle`` with the turn's commit. While the turn
      runs, whoever runs it records the id by the same rule ahead of each
      autosave, as the agent says it then, so what ``None`` leaves can be the
      session of this very turn. An abandoned turn clears it whatever this
      holds, so that the next client is seeded from the frozen transcript and
      does not resume a session that may have gone further. A driver that saves
      a turn which no commit carried records the id by the same rule, and a
      session takes it off with the first of a reply on a backend that keeps
      none.
  """

  def __init__(self, conv_id, cancel=None, parent=None):
    self.id = "t_" + uuid.uuid4().hex[:12]
    self.conv_id = conv_id
    self.cancel = cancel if cancel is not None else CancelToken()
    self.parent = parent
    self.outcome = None
    self.settle_result = None
    self.settle_error = ""
    self.lease = None
    # For whoever runs the turn: what it keeps about the reply in progress.
    # The turn does not read it; the snapshot function it was bound to does.
    self.reply = None
    # What the conversation is to record as its resume id when the turn is
    # committed: None leaves it alone, a one-item tuple sets it to that item.
    self.resume_point = None
    # Reentrant: a sink called under the lock may come back into the turn.
    self._lock = threading.RLock()
    self._state = RUNNING
    self._cancel_reasons = ()
    self._hooks = []
    self._hurry_hooks = []
    self._hurried = False
    self._children = []
    self._pending = {}                 # request id -> Future
    self._notes = {}                   # request id -> note, until closed
    self._disposition_taken = False
    self._agent = None
    self._conv = None
    self._storage = None
    self._sink = None
    self._snapshot = None
    self._committable = True
    self._frozen = None
    self._frozen_error = ""              # why there is no frozen snapshot
    self._frozen_number = None
    self._numbered = threading.Event()   # the frozen snapshot has its number
    self._settling = threading.Lock()    # one commit
    self._settled = threading.Event()
    self._worker_started = False
    self._worker_returned = False
    self._threads = 0                    # started and not finished
    if parent is not None:
      state, reason = parent._adopt(self)
      if state == CANCELLING:
        self.request_cancel(reason)
      elif state != RUNNING:
        self._close_with_parent()

  # ---- binding -------------------------------------------------------------

  def bind(self, **what):
    """Attach what the turn acts on. Only the names given are changed.

    Parameters
    ----------
    agent : object
        Whose worker runs the turn, for ``agents_of_open_children`` of the
        turn that launched this one.
    conversation : Conversation
        Where ``append`` puts messages, and what a snapshot is taken of.
    storage : ConversationStorage
        Where snapshots are saved, through its ``issue_snapshot``,
        ``close_snapshot`` and ``save_snapshot``, and asked with ``can_write``
        about a lease that says ``unwritable``; ``None`` for a turn that saves
        nothing.
    lease : object
        Presented to storage with every write, and as the turn is closed.
    reply : object
        What whoever runs the turn keeps for it.
    sink : callable
        ``sink(event)``, where ``emit`` delivers. It must not block.
    snapshot : callable
        ``snapshot(cut_off) -> Conversation``, the newest resumable snapshot:
        the conversation plus the reply in progress. ``cut_off`` is true for
        an abandoned turn, whose reply is marked as cut off and whose open
        tool calls are answered. Called under the turn's lock.
    committable : bool
        False for a turn that owns no transcript of its own, such as a
        child's, whose record lives in its parent.

    Notes
    -----
    One step under the turn's lock: a child can be closed by its parent while
    it is being bound, and that close sees all of the binding or none of it.
    """
    names = {"agent": "_agent", "conversation": "_conv",
             "storage": "_storage", "lease": "lease", "reply": "reply",
             "sink": "_sink", "snapshot": "_snapshot",
             "committable": "_committable"}
    with self._lock:
      for name, value in what.items():
        setattr(self, names[name], value)

  @property
  def state(self):
    with self._lock:
      return self._state

  @property
  def cancel_reason(self):
    reasons = self.cancel_reasons
    return reasons[0] if reasons else ""

  @property
  def cancel_reasons(self):
    with self._lock:
      return self._cancel_reasons

  @property
  def orphaned(self):
    # The parent's lock alone is taken, never with this turn's.
    parent = self.parent
    return parent is not None and parent.state in (CLOSED, SETTLED)

  def _adopt(self, child):
    # One step, so that a child is either seen by the parent's cancel and
    # close or is told here that they have been. What follows from the state
    # is done by the child, after this turn's lock is released.
    with self._lock:
      self._children.append(child)
      return self._state, self.cancel_reason

  def agents_of_open_children(self):
    """The agents at work for the turn's children, and for theirs, at any
    depth. For whoever asks how long the turn may take to end when it is
    stopped (``base.cancel_drain_seconds_of``). On an API backend it ends when
    they have, since they run on its worker. ``claude_agent`` waits for its own
    for five seconds at most, and leaves behind what has not returned.

    A child counts while it is running or cancelling. One that is still being
    built has no agent yet, and is not in here.

    Returns
    -------
    list
    """
    with self._lock:
      children = list(self._children)
    agents = []
    for child in children:
      with child._lock:                  # one turn's lock at a time
        is_open = child._state in (RUNNING, CANCELLING)
        agent = child._agent
      if is_open:
        if agent is not None:
          agents.append(agent)
        agents.extend(child.agents_of_open_children())
    return agents

  # ---- what a worker does through the turn ---------------------------------

  def publish(self, fn):
    """Run ``fn()`` under the turn's lock while the turn is running or
    cancelling.

    ``fn`` must be short and must not block: no file I/O, no waiting.

    Returns
    -------
    bool
        ``False``, with ``fn`` not called, once the turn is closed.
    """
    with self._lock:
      if self._state not in (RUNNING, CANCELLING):
        return False
      fn()
      return True

  def emit(self, event):
    """Deliver ``event`` to the turn's sink. ``False`` once closed."""
    sink = self._sink
    if sink is None:
      return self.publish(lambda: None)
    return self.publish(lambda: sink(event))

  def append(self, message):
    """Append ``message`` to the conversation. ``False`` once closed."""
    return self.publish(lambda: self._conv.append(message))

  def save_snapshot(self, reindex=False):
    """Autosave the newest resumable snapshot, with the resume id that is on
    record now (see ``resume_point``).

    The snapshot's number is taken before the state is checked. A close that
    comes after the check has passed therefore always holds a higher number,
    and storage refuses this save at its replace.

    Returns
    -------
    bool
        Whether the snapshot was written.

    Raises
    ------
    Exception
        Whatever storage raises; the caller decides what a failed autosave
        costs.
    """
    storage = self._storage
    if storage is None or not self._committable or self._saves_nothing():
      return False
    number = storage.issue_snapshot(self.conv_id)
    taken = []
    if not self.publish(lambda: taken.append(self._snapshot_now(False))):
      return False
    if taken[0] is None:
      return False
    from qttbx.widgets.chat.agent.storage import SAVE_WRITTEN
    return storage.save_snapshot(
      taken[0], reindex=reindex, snapshot=number,
      lease=self.lease) == SAVE_WRITTEN

  def _saves_nothing(self):
    """Whether the turn's lease is for a directory that cannot be written now.

    The program runs there and saves nothing, so the turn has no commit to
    make and tries no save: a try would only fail, once for each autosave
    and once more at the end. A permission can come back while the turn runs,
    so storage is asked each time whether that is still so. It tries the
    directory, so this is never called under the turn's lock.
    """
    return (getattr(self.lease, "unwritable", False)
            and not self._storage.can_write(self.lease))

  def _snapshot_now(self, cut_off):
    if self._snapshot is not None:
      return self._snapshot(cut_off)
    conv = self._conv
    if conv is None:
      return None
    from qttbx.widgets.chat.agent.conversation import Conversation
    return Conversation(meta=conv.meta, messages=list(conv.messages))

  # ---- interactions --------------------------------------------------------

  def open_interaction(self, request_id, emit, note=None):
    """Show the user a request and return the future its answer arrives in.

    Registration and delivery are one critical section: ``emit`` is called
    under the turn's lock, unlike a cancel hook, so that a cancel cannot fall
    between the two and miss a card that is about to appear. ``emit`` must
    therefore not block. If it raises, the caller gets the exception, and
    ``request_id`` stays registered until the turn ends.

    Parameters
    ----------
    request_id : str
        Unique to this request.
    emit : callable
        ``emit()``, which delivers the request toward the user.
    note : object, optional
        Kept with the interaction for ``interaction_note``. The turn does not
        read it.

    Returns
    -------
    concurrent.futures.Future
        Gets the response given to ``resolve_interaction``. It is cancelled
        when the turn is cancelled or closed first. On a turn that is not
        running it is already cancelled, and ``emit`` was not called.
    """
    future = concurrent.futures.Future()
    with self._lock:
      if self._state == RUNNING:
        self._pending[request_id] = future
        self._notes[request_id] = note
        emit()
        return future
    future.cancel()
    return future

  def resolve_interaction(self, request_id, response):
    """Give a pending interaction its answer.

    Parameters
    ----------
    request_id : str
    response : object
        The result its future gets.

    Returns
    -------
    bool
        Whether ``request_id`` was pending on this turn. ``False`` for an
        unknown id, one already answered and one the turn cancelled. ``True``
        does not promise that a waiter got the response: it may have cancelled
        its own future.
    """
    with self._lock:
      future = self._pending.pop(request_id, None)
    if future is None:
      return False
    try:
      future.set_result(response)
    except concurrent.futures.InvalidStateError:
      pass                               # the waiter itself gave up on it
    return True

  def owns_interaction(self, request_id):
    """Whether ``request_id`` is pending on this turn now."""
    with self._lock:
      return request_id in self._pending

  def interaction_note(self, request_id):
    """The note of an interaction this turn issued, pending or not.

    Returns
    -------
    object or None
        ``None`` for an unknown id, and for every id once the turn is closed.
    """
    with self._lock:
      return self._notes.get(request_id)

  def _take_pending(self):
    # Under the turn's lock. The caller cancels what it gets after releasing
    # it: cancelling a future runs its callbacks.
    futures = list(self._pending.values())
    self._pending.clear()
    return futures

  # ---- cancellation --------------------------------------------------------

  def request_cancel(self, reason):
    """Ask for a cancel: running to cancelling, cancel the pending
    interactions, and run the cancel hooks.

    The first reason is the turn's (``cancel_reason``). On a turn that is
    already cancelling, another one is added to ``cancel_reasons`` and nothing
    else changes. On a turn that is closed, or settled with its disposition not
    yet taken, the reason is recorded as a veto on the frozen outcome and
    nothing else changes.

    Parameters
    ----------
    reason : str
        Why: ``"stop"``, ``"timeout"``, ``"interrupt"``, ``"close"``, ...
    """
    reason = reason or "cancelled"
    with self._lock:
      if self._state == CANCELLING:
        if reason not in self._cancel_reasons:
          self._cancel_reasons += (reason,)
        return
      if self._state != RUNNING:
        outcome = self.outcome
        if not self._disposition_taken and outcome is not None \
           and not outcome.driver_cancel:
          outcome.driver_cancel = reason
        return
      self._state = CANCELLING
      self._cancel_reasons = (reason,)
      self.cancel.set()
      hooks, self._hooks = self._hooks, []
      children = list(self._children)
      futures = self._take_pending()
    for future in futures:
      future.cancel()
    for hook in hooks:
      hook._run()
    for child in children:
      child.request_cancel(reason)

  def on_cancel(self, fn):
    """Register ``fn()`` to be called by ``request_cancel``.

    A hook signals -- shuts a connection down, wakes a wait -- and must not
    block. Registration and cancellation are decided under one lock, so a
    hook registered on a turn that is no longer running runs at once, in the
    registering thread, and none goes unrun. A hook runs at most once.

    Returns
    -------
    object
        A handle whose ``remove()`` drops the hook once its resource has been
        released normally.
    """
    hook = _Hook(self, "_hooks", fn)
    with self._lock:
      if self._state == RUNNING:
        self._hooks.append(hook)
        return hook
    hook._run()
    return hook

  def on_hurry(self, fn):
    """Register ``fn()`` to be called by ``hurry``, for a wait that only waits
    for the turn's sub-agents: whoever makes it registers what ends it, for as
    long as it lasts.

    As a cancel hook, ``fn`` signals and must not block, and no turn's lock is
    held as it is called. Unlike one, it stays registered until it is removed,
    whatever becomes of the turn, and each ``hurry`` until then calls it. On a
    turn that was hurried already it is called at once as well, in the
    registering thread, so that no wait goes on for having begun too late.

    Returns
    -------
    object
        A handle whose ``remove()`` drops ``fn`` once the wait is over.
    """
    hook = _Hook(self, "_hurry_hooks", fn)
    with self._lock:
      self._hurry_hooks.append(hook)
      hurried = self._hurried
    if hurried:
      hook._run()
    return hook

  def hurry(self):
    """End the waits that only wait for the turn's sub-agents: call what
    ``on_hurry`` has registered, on this turn and on its open children, at any
    depth.

    For a driver that has no more time for a turn that it has cancelled, before
    it gives the turn up. A turn that waited for nothing else then ends by
    itself. What has not returned of its children is left behind, and what that
    has done is not kept, even if it was about to return. The state, the token
    and the reasons of a cancel stay as they are. It can be called again.

    The lock of each of these turns is taken for a moment, one at a time, so
    this is not for a signal handler.

    Returns
    -------
    bool
        Whether anything was registered at that moment. If so, the worker is
        about to close the turn and needs a moment for it. If not, there was no
        such wait just then, and the worker is held by something else, if at
        all. It may need no more than a moment all the same: it can have only
        just left such a wait, or get to one later, which ends at once on one of
        the turns that were told. A child that is made later was not told.
    """
    with self._lock:
      self._hurried = True
      hooks, children = list(self._hurry_hooks), list(self._children)
    for hook in hooks:
      hook._run()
    waited = bool(hooks)
    for child in children:
      if child.state in (RUNNING, CANCELLING):
        waited = child.hurry() or waited
    return waited

  # ---- the end of the turn -------------------------------------------------

  def close(self, outcome):
    """To closed: freeze the outcome and the newest snapshot, once.

    Interactions still pending are cancelled, so that nobody is left waiting.
    Every child that is still open is cancelled and closed as well, as
    abandoned with the error ``"parent"``, and so are its own children; one
    that is already closed keeps its outcome. Idempotent. The first call wins
    and every call returns its outcome.

    Only the first call closes the children. A second one, on another thread,
    can return while some of them are still open; ``settle`` waits until the
    first is done with them.

    The turn is closed whatever fails here, with its outcome. If its snapshot
    cannot be taken there is nothing to commit, and ``settle`` reports that as
    a failed commit, with the error.

    Parameters
    ----------
    outcome : TurnOutcome

    Returns
    -------
    TurnOutcome
        The frozen outcome.

    Raises
    ------
    Exception
        What taking the turn's own snapshot raised, else the first error that
        closing a child raised, or what storage raised as it numbered the
        snapshot. The turn is closed by then and ready to be settled. Every
        child was tried, unless closing one of them was interrupted (by a
        ``KeyboardInterrupt``, say): that is raised at once, and the children
        after it stay open.
    """
    own_error, child_error = self._close(outcome)
    if own_error is not None:
      raise own_error
    if child_error is not None:
      raise child_error
    return self.outcome

  def _close(self, outcome):
    """What ``close`` does. Returns the error of the turn's own snapshot and
    the first one of a child's close, each ``None`` if there was none."""
    own_error = child_error = None
    with self._lock:
      if self._state in (CLOSED, SETTLED):
        return None, None
      if self._cancel_reasons and not outcome.driver_cancel:
        outcome.driver_cancel = self.cancel_reason
      try:
        self._frozen = self._snapshot_now(outcome.kind == KIND_ABANDONED)
      except BaseException as exc:
        # Raised by the caller of this, once the turn is closed: one left open
        # would keep its waiters, and its agent, for good.
        own_error = exc
        self._frozen_error = str(exc) or type(exc).__name__
      self.outcome = outcome
      self._state = CLOSED
      self._hooks = []
      self._notes.clear()
      children = list(self._children)
      futures = self._take_pending()
    for future in futures:
      future.cancel()
    try:
      for child in children:
        try:
          child._close_with_parent()
        except Exception as exc:
          if child_error is None:        # returned once all were tried
            child_error = exc
      # The number is reserved, and the floor raised to it, outside the turn's
      # lock: the two locks are never held together. An autosave that passed
      # its state check took its number before this one. None is reserved if
      # the lease has ended meanwhile; the commit is refused for that.
      storage = self._storage
      if storage is not None and self._committable \
         and self._frozen is not None:
        self._frozen_number = storage.close_snapshot(self.conv_id, self.lease)
    finally:
      self._numbered.set()
    return own_error, child_error

  def _close_with_parent(self):
    # The parent is over. The cancel comes first: it runs the hooks, which a
    # close alone drops, and sets the token the worker polls.
    if self.state in (CLOSED, SETTLED):
      return
    self.request_cancel(_PARENT)
    self.close(TurnOutcome(kind=KIND_ABANDONED, error=_PARENT))

  def abandon(self, reason):
    """Close a turn whose worker has not returned, cancelling its pending
    interactions, and its open children with it. For the way out of the
    program only.

    Parameters
    ----------
    reason : str
        One of ``ABANDON_REASONS``.

    Returns
    -------
    TurnOutcome
        Of kind ``abandoned``; or, if the worker closed the turn first, the
        outcome it froze, with ``reason`` kept on it as a veto. Also when the
        turn's own snapshot could not be taken, for which ``close`` raises:
        ``settle``, which the driver calls next, reports it as ``failed`` with
        the error in ``settle_error``.

    Raises
    ------
    Exception
        As ``close`` does for a child that failed to close, or for storage.
        The turn is closed by then and ready to be settled.
    """
    if reason not in ABANDON_REASONS:
      raise ValueError("a turn is abandoned for one of %s, not %r"
                       % (", ".join(ABANDON_REASONS), reason))
    self.request_cancel(reason)
    own_error, child_error = self._close(
      TurnOutcome(kind=KIND_ABANDONED, error=reason))
    if child_error is not None:
      raise child_error
    if own_error is not None and not isinstance(own_error, Exception):
      raise own_error                    # an interrupt, and not a failure
    return self.outcome

  def settle(self):
    """Closed to settled: make the one final commit.

    If storage refuses it in passing (``SaveRefused.passing``), it is tried once
    more, at once: there may be no later save to make up for it.

    Called by whoever made the turn. A second caller waits for the first and
    gets its result, however long the commit takes. So a driver on its way out,
    which waits for nothing longer than its deadline allows, calls this as a
    stage of that (``deadline.ExitDeadline.prepare``).

    Returns
    -------
    str
        ``committed``, ``failed`` or ``not_applicable``. ``failed`` as well
        when ``close`` could not take the snapshot to commit.

    Raises
    ------
    RuntimeError
        If the turn is not closed yet.
    """
    with self._lock:
      if self._state == SETTLED:
        return self.settle_result
      if self._state != CLOSED:
        raise RuntimeError("only a closed turn can be settled; this one is %s"
                           % self._state)
    self._numbered.wait()
    with self._settling:
      with self._lock:
        if self._state == SETTLED:
          return self.settle_result
      result, error = self._commit()
      with self._lock:
        self.settle_result = result
        self.settle_error = error
        self._state = SETTLED
      self._settled.set()
    return result

  def _commit(self):
    storage = self._storage
    if storage is None or not self._committable:
      return NOT_APPLICABLE, ""
    from qttbx.widgets.chat.agent.storage import SAVE_REFUSED
    try:
      if self._saves_nothing():
        return NOT_APPLICABLE, ""
      if self._frozen_error:
        return FAILED, self._frozen_error
      frozen = self._frozen
      if frozen is None:
        return NOT_APPLICABLE, ""
      point = self.resume_point
      if self.outcome is not None and self.outcome.kind == KIND_ABANDONED:
        point = (None,)
      if point is not None:
        # The frozen snapshot shares the conversation's metadata, so the id is
        # also what the live conversation holds from here on.
        frozen.meta.agent_session_id = point[0]

      def save():
        return storage.save_snapshot(
          frozen, reindex=True, snapshot=self._frozen_number, lease=self.lease)

      status = save()
      if getattr(status, "passing", False):      # a plain status has none
        status = save()
    except Exception as exc:
      return FAILED, str(exc) or type(exc).__name__
    if status == SAVE_REFUSED:
      return FAILED, getattr(status, "reason", "") or "the save was refused"
    # WRITTEN, or SUPERSEDED: a snapshot of the conversation at least as new
    # is on disk, and saves are snapshots of the whole conversation.
    return COMMITTED, ""

  def wait_settled(self, timeout):
    """Wait, with a bound, until the turn is settled, whichever thread makes the
    commit; this makes none.

    For whoever goes on as soon as the turn is saved. Its worker may not have
    returned by then, nor what it started, for which there is ``wait_drained``.
    The window and the headless run do not use this: they wait for the worker,
    and on their way out for a ``settle`` that is a stage of their deadline.

    Returns
    -------
    bool
        Whether the turn is settled.
    """
    return self._settled.wait(timeout)

  def take_disposition(self):
    """Hand the frozen outcome to its one owner, once.

    What follows a finished turn -- the exit status, the composer, a retry, a
    continuation -- is decided by one owner, which reads the outcome here.
    Until it has, a cancel that arrives is still recorded on the outcome.

    Returns
    -------
    TurnOutcome or None
        ``None`` if the turn is not closed, or the outcome was already taken.
    """
    with self._lock:
      if self._state not in (CLOSED, SETTLED) or self._disposition_taken:
        return None
      self._disposition_taken = True
      return self.outcome

  # ---- drained -------------------------------------------------------------

  @property
  def drained(self):
    with _drain:
      return self._is_drained()

  def _is_drained(self):
    if self._threads or (self._worker_started and not self._worker_returned):
      return False
    return all(child._is_drained() for child in list(self._children))

  def _update_undrained(self):
    # Under ``_drain``, after what is running for this turn changed. That can
    # change the answer for every ancestor too.
    node = self
    while node is not None:
      if node._is_drained():
        _undrained.discard(node)
      else:
        _undrained.add(node)
      node = node.parent
    _drain.notify_all()

  def _worker_begins(self):
    with _drain:
      self._worker_started = True
      self._update_undrained()

  def _worker_ends(self):
    with _drain:
      self._worker_returned = True
      self._update_undrained()

  def _count_thread(self, change):
    with _drain:
      self._threads += change
      self._update_undrained()

  def start_thread(self, fn, name=None):
    """Run ``fn()`` on a daemon thread that belongs to the turn.

    The turn is not drained until the thread has finished, however ``fn``
    ends. It can be called in any state: a turn that is over still releases
    what it held, and does it here so that nobody has to wait for it.

    Parameters
    ----------
    fn : callable
        An exception it raises goes to ``threading.excepthook``.
    name : str, optional
        The thread's name.

    Returns
    -------
    threading.Thread
        The thread, started.

    Raises
    ------
    RuntimeError
        If the thread cannot be started; ``fn`` is not run.
    """
    def run():
      try:
        fn()
      finally:
        self._count_thread(-1)

    thread = threading.Thread(target=run, name=name, daemon=True)
    # Counted before it starts, so that the turn is never drained in between.
    self._count_thread(1)
    try:
      thread.start()
    except Exception:                    # it never ran, so it cannot say so
      self._count_thread(-1)
      raise
    return thread

  def wait_drained(self, timeout):
    """Wait for the turn's worker, threads and children to return.

    Returns
    -------
    bool
        Whether the turn is drained.
    """
    with _drain:
      return _drain.wait_for(self._is_drained, timeout)


class AgentSlot:
  """The one live worker an agent may have.

  Kept for each agent and not for each session, because sessions come and go
  around one agent. Made by ``slot_for``.
  """

  def __init__(self):
    self._lock = threading.Lock()
    self._turn = None                  # the turn that holds the slot
    self._last = None                  # the newest turn taken
    self._abandoned = False

  @property
  def turn(self):
    """The turn whose worker is running on the agent, or ``None``."""
    with self._lock:
      # An abandoned turn keeps the slot after its worker has returned.
      return None if self._abandoned else self._turn

  def take(self, turn):
    """Record that ``turn``'s worker is starting on the agent.

    Raises
    ------
    RuntimeError
        If a worker is still running on the agent, or one was abandoned. A
        driver that gets here has a bug: it checks ``ready()`` first, and an
        ordinary busy refusal is its own to make.
    """
    with self._lock:
      if self._abandoned or self._turn is not None:
        raise RuntimeError(
          "the agent already has a live worker (turn %s); a second turn "
          "cannot start on it" % self._turn.id)
      self._turn = turn
      self._last = turn
    turn._worker_begins()

  def free(self, turn):
    """Record that ``turn``'s worker has returned.

    Nothing changes for a turn that does not hold the slot. After an
    abandonment the slot is not handed on: the turn is drained, and the agent
    is never ready again in this process.
    """
    with self._lock:
      if self._turn is not turn:
        return
      outcome = turn.outcome
      if outcome is not None and outcome.kind == KIND_ABANDONED:
        self._abandoned = True
      else:
        self._turn = None
    turn._worker_ends()

  def ready(self):
    """Whether a new turn may start: no live worker, and the newest turn
    settled."""
    with self._lock:
      if self._abandoned or self._turn is not None:
        return False
      last = self._last
    return last is None or last.state == SETTLED


def slot_for(agent):
  """The slot of ``agent``, made on first use.

  A function and not a method, so it needs nothing from the agent's class:
  the backends do not share a base class, and a test fake has none of this.

  Returns
  -------
  AgentSlot
  """
  slot = getattr(agent, _SLOT_ATTRIBUTE, None)
  if isinstance(slot, AgentSlot):
    return slot
  with _slots_lock:
    slot = getattr(agent, _SLOT_ATTRIBUTE, None)
    if isinstance(slot, AgentSlot):
      return slot
    kept = _slots_elsewhere.get(id(agent))
    if kept is not None and kept[0] is agent:
      return kept[1]
    slot = AgentSlot()
    try:
      setattr(agent, _SLOT_ATTRIBUTE, slot)
    except (AttributeError, TypeError):
      # An agent that takes no new attribute. The agent is kept with its
      # slot, so the id cannot be reused while the entry lives.
      _slots_elsewhere[id(agent)] = (agent, slot)
    return slot


def undrained_turns():
  """Every turn with a worker or a thread, or a child's, that has not
  returned.

  Each stays referenced here until it drains, or the process ends. The
  executable asks for it when the window has closed or the run is over, each
  of which waits for its own turn only: with one still here the program waits
  for what is left of the deadline of the exit, and then ends without waiting
  for it (``agent/deadline.py``).

  Returns
  -------
  list of Turn
  """
  with _drain:
    return list(_undrained)

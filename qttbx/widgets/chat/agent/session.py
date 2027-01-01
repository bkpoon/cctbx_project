"""``AgentSession`` — multi-iteration tool loop orchestrator.

Wraps any ``Agent``. Pure-Python; no Qt. ``QtAgentRunner`` (in
``runner.py``) wraps this to emit Qt signals on the GUI thread.
"""

import copy
import json
import sys
import time
import uuid

from libtbx.utils import Sorry

from qttbx.widgets.chat.agent.conversation import (
  Conversation, ContentBlock, Message, now)
from qttbx.widgets.chat.agent.errors import TurnCancelled
from qttbx.widgets.chat.agent.events import (
  BOUNDARY, CANCELLED, TERMINAL, AgentError, ImageEmitted, ServerToolResult,
  ServerToolUsed, Thinking, TextDelta, ToolResultObserved, ToolResultsBatched,
  ToolUseRequested, TurnDone, TokenUsage as TokenUsageEvent,
  classify_turn_done)
from qttbx.widgets.chat.agent.tools import (
  ToolApprovalRequest, record_tool_remember)
from qttbx.widgets.chat.agent.turn import (
  CANCELLING, FAILED, KIND_CANCELLED, KIND_CRASHED, KIND_FINISHED,
  KIND_NO_TERMINAL_EVENT, KIND_PROVIDER_ERROR, KIND_TURN_CAP, RUNNING, Turn,
  TurnOutcome, slot_for)


# Events that add content to the in-progress assistant message. The mid-turn
# autosave fires only on these -- never on a TurnDone, which adds none: the
# save that follows it, a tool round's checkpoint or the turn's final commit,
# has the reply whole (see _collect_one_response).
_CONTENT_EVENT_TYPES = (
  TextDelta, Thinking, ToolUseRequested, ServerToolUsed, ServerToolResult,
  ImageEmitted)


# Two rapid iteration checkpoints inside this window coalesce into one write:
# storage.save is a full-file rewrite, so a burst of sub-250ms tool calls
# must not rewrite messages.json per call. Freshness target is per-iteration,
# not per-write; a hard kill inside the window loses only those sub-250ms
# iterations until the next save heals.
_CHECKPOINT_FLOOR_S = 0.25


# Tags, in ``data``, the text block that stands in a reply for an image whose
# bytes could not be stored. See ``is_image_stand_in``.
_IMAGE_NOT_KEPT_KEY = "image_not_kept"


def is_image_stand_in(block):
  """Whether ``block`` stands for an image that could not be stored. Its text
  is the session's and not the model's: what the model writes after it starts
  a block of its own, and a reader of the model's words skips it."""
  return bool(block.data.get(_IMAGE_NOT_KEPT_KEY))


def _said(exc):
  """What ``exc`` says, or the name of its type if it says nothing."""
  text = str(exc)
  return text if text.strip() else type(exc).__name__


def _new_id(prefix=""):
  return prefix + uuid.uuid4().hex[:12]


class _TurnRecord:
  """What the session keeps for one turn, on the turn (``Turn.reply``): the
  reply in progress, the tool calls that have no answer in the conversation
  yet, and how the turn ended.

  ``msg``, ``calls`` and ``answered`` are changed only under the turn's lock,
  so that a snapshot taken by another thread sees them whole. So is
  ``question_id``, which the user's answer is checked against. The rest is
  read by the turn's worker alone, which sets ``rounds``, ``how``, ``held``
  and ``crash`` without the lock."""

  def __init__(self):
    self.msg = None                  # the reply being streamed; not yet appended
    self.calls = []                  # tool calls with no answer appended yet
    self.answered = []               # the results there are for them so far
    self.rounds = 0                  # model responses asked for
    self.how = None                  # an outcome kind, set where the turn ends
    self.terminal = None             # the response's terminal TurnDone, if any
    self.error = None                # its AgentError, when no terminal came
    self.late_error = None           # an error that followed the terminal
    self.boundary = False            # the response ended a tool round
    self.held = []                   # events held from the terminal or error on
    self.crash = ""
    self.question_id = None          # the newest question asked, pending or not

  def begin_response(self, msg):
    self.msg, self.calls, self.answered = msg, [], []
    self.terminal = self.error = self.late_error = None
    self.boundary = False

  def ended(self):
    """Whether the response has had its terminal event or an error. From
    then on its events are held, and nothing is dispatched after it."""
    return self.terminal is not None or self.error is not None

  def dispatches(self):
    """Whether the response ended a tool round: a boundary arrived, and no
    terminal or error did. Only then are its tools run and the model asked
    again."""
    return self.boundary and not self.ended()

  def note(self, event):
    """Record what ends a response: a boundary, its first terminal, and
    its errors."""
    if isinstance(event, TurnDone):
      kind = classify_turn_done(event)
      if kind == BOUNDARY:
        self.boundary = True
      elif self.terminal is None and kind == TERMINAL:
        self.terminal = event
    elif isinstance(event, AgentError):
      if self.terminal is not None:
        if self.late_error is None:
          self.late_error = event
      else:
        self.error = event           # the last one is the one that ended it

  def ended_without_a_boundary(self):
    """The kind of a turn whose last response did not end a tool round."""
    if self.terminal is not None:
      return KIND_FINISHED
    if self.error is not None:
      return KIND_PROVIDER_ERROR
    return KIND_NO_TERMINAL_EVENT

  def outcome(self):
    kind = self.how or KIND_CRASHED
    out = TurnOutcome(kind=kind, rounds=self.rounds)
    if kind == KIND_FINISHED:
      out.finish = getattr(self.terminal, "finish", "") or ""
      if self.late_error is not None:
        out.late_error = self.late_error.message
    elif kind == KIND_PROVIDER_ERROR:
      out.error = self.error.message
    elif kind == KIND_CRASHED:
      out.error = self.crash
    return out


def _resumable_snapshot(conv, record, cut_off):
  """The newest snapshot of ``conv`` that can be resumed from: its messages
  plus the reply in progress.

  For an autosave the reply goes in as it is; storage trims a tail that ends
  in an unanswered tool call. For a turn that is cut off -- its worker has not
  returned and never will be waited for -- the reply is copied, marked as
  cancelled, and its open tool calls are answered, so that what is saved is
  whole and nothing the worker does afterward can change it. A call that has
  a result keeps it; the others are answered as cancelled.

  Called under the turn's lock."""
  messages = list(conv.messages)
  if record is None:
    return Conversation(meta=conv.meta, messages=messages)
  msg = record.msg
  if msg is not None and msg.content:
    if cut_off:
      msg = copy.deepcopy(msg)
      msg.stop_reason = "cancelled"
    messages.append(msg)
  if cut_off and record.calls:
    messages.append(Message(
      role="user", timestamp=now(),
      content=copy.deepcopy(_ordered_tool_result_blocks(
        record.calls, record.answered, "Cancelled by user."))))
  return Conversation(meta=conv.meta, messages=messages)


class AgentSession:
  """Pure-Python orchestrator for the chat tool loop.

  Reusable in any context (UI thread, worker thread, headless subagent).
  Wrappers (Qt or otherwise) add transport / signaling but don't change
  the loop semantics.

  Parameters
  ----------
  agent : Agent
      Backend that streams turns and exposes tool specs.
  conversation : Conversation
      Conversation this session appends messages to.
  storage : object
      Attachment store used to persist emitted images.
  tools : object
      Tool registry providing specs and dispatch (builtin/skill/MCP).
  policy : object
      Approval policy resolving each tool name to allow/deny/ask.
  profile : object
      Active profile/configuration for the session.
  depth : int, optional
      Nesting depth; ``0`` is the top-level session, ``> 0`` a subagent.
  on_event : callable, optional
      Callback invoked with each emitted event. Defaults to a no-op.
  log : file-like, optional
      Stream for log output. Defaults to ``sys.stdout``.
  approvals : ApprovalCoordinator, optional
      Shared approval coordinator; a fresh one is created when not injected.
  attachment_conv_id : str, optional
      Conversation an emitted image's bytes are filed under. Defaults to this
      session's own conversation id, which is right for every top-level
      session. A SUBAGENT must override it with the PARENT's id: a child
      conversation is never saved (its transcript lives inside the parent's
      ``SubagentRecord``), so attachments written under the child's id create a
      directory for a conversation that does not exist, and the record's image
      blocks -- resolved against the conversation the record is stored under --
      point at nothing.
  verbose : bool or None, optional
      Provenance for the per-message stamp (``Message.verbose``): whether the
      host's verbose mode is on. ``None`` (default) -- the host has no such
      concept; messages stay unstamped. Never read back to configure anything.
  tool_round_note : callable, optional
      ``note(agent, messages) -> ContentBlock or None``, asked once per
      tool round after the tools ran, with the live ``conv.messages`` so
      the provider can read which notes the history already holds. The
      block it returns -- a NOTE block (``NOTE_BLOCK_KEY``) with a stage
      ``note_stage`` can read and non-empty text; the provider owns any
      further tags -- rides that round's tool-result message: the model
      reads it on its very next call, inside the turn, and it stays there
      -- persisted, replayed where it first went -- because removing it
      later would edit history behind the thinking blocks the model
      produced after reading it. This is the in-turn delivery path for a
      note whose moment is mid-turn -- the context-pressure handoff, whose
      send-time delivery never arrives in a run that is one long turn. A
      raising provider, or one handing back anything but such a block, is
      logged and skipped; the tool results are never at risk.
  """

  def __init__(self, agent, conversation, storage, tools, policy,
               profile, depth=0, on_event=None, log=None,
               approvals=None, autosave_interval_s=5.0, clock=None,
               attachment_conv_id=None, verbose=None, tool_round_note=None):
    self.agent = agent
    self.tool_round_note = tool_round_note
    self.conv = conversation
    self.storage = storage
    self.attachment_conv_id = (attachment_conv_id if attachment_conv_id
                               else conversation.meta.id)
    # Tell the agent WHERE this session files attachments, because it is the
    # agent that has to read them back. An agent re-sending an image block on a
    # later round resolves it against the conversation it is driving, which for
    # a child is the child's own id -- while the bytes were written under the
    # PARENT's. Writing to one id and reading from another means a child handed
    # an image by a tool cannot see it on its next round at all: the load fails
    # and the whole turn dies on a missing attachment. Duck-typed, and offered
    # here rather than per turn because the answer cannot change for the life
    # of a session.
    setter = getattr(agent, "set_attachment_conv_id", None)
    if callable(setter):
      setter(self.attachment_conv_id)
    self.tools = tools
    self.policy = policy
    self.profile = profile
    # Provenance for the per-message stamp (see _new_assistant_msg): whether
    # the host's verbose mode is on for this session. Three-state, and this
    # seam OWNS the normalization: None (the default) means the host has no
    # such concept and messages stay unstamped; anything else is coerced to
    # a bool (phenix.agent passes True/False). Never read back to configure
    # anything.
    self.verbose = None if verbose is None else bool(verbose)
    self.depth = depth
    self.autosave_interval_s = autosave_interval_s
    self._clock = clock or time.monotonic
    self._last_autosave = 0.0
    self._last_checkpoint = None       # None: first checkpoint always writes
    self.on_event = on_event or (lambda ev: None)
    self.log = log if log is not None else sys.stdout

    # Shared with the claude_agent backend (chat_window builds one coordinator
    # and injects it into both); each turn is attached to it as it starts. A
    # fresh one is created when no caller injects it.
    from qttbx.widgets.chat.agent.approval import ApprovalCoordinator
    self.approvals = approvals or ApprovalCoordinator()

    # Set when run_turn starts; consulted by tool handlers. ``turn`` is the
    # turn in progress, or the last one run: every event, transcript change
    # and save of a turn goes through it.
    self.cancel = None
    self.turn = None
    # The lease on the conversation, set by the driver that holds it. Each
    # turn copies it when it is made and presents it with every write.
    self.lease = None
    self.sub_id = _new_id("sa_") if depth > 0 else None
    self.started_at = now()

  # ---- main loop -----------------------------------------------------------

  def new_turn(self, cancel=None, sink=None):
    """Make the turn for the next request.

    A driver makes the turn, keeps it, hands it to ``run_turn`` and settles
    it. A caller of ``run_turn`` that passes none gets one made, settled and
    released for it.

    Parameters
    ----------
    cancel : CancelToken, optional
        The token to use; one is made when none is given.
    sink : callable, optional
        Where the turn's events go. Defaults to this session's ``on_event``,
        read when each event is delivered.

    Returns
    -------
    Turn
    """
    return self.bind_turn(Turn(self.conv.meta.id, cancel=cancel), sink)

  def bind_turn(self, turn, sink=None):
    """Make ``turn`` one that this session can run: give it a fresh reply
    record, and attach the session's agent, conversation, storage and lease.

    ``new_turn`` does this for the turn it makes. A turn made elsewhere -- a
    child's is made when its launch is accepted, before the child has a
    session -- is bound here and then handed to ``run_turn``.

    Parameters
    ----------
    turn : Turn
        Keeps its own ``conv_id``, cancel token and parent.
    sink : callable, optional
        As for ``new_turn``.

    Returns
    -------
    Turn
        ``turn``.
    """
    record = _TurnRecord()
    turn.bind(
      agent=self.agent, conversation=self.conv, storage=self.storage,
      lease=self.lease, reply=record,
      sink=sink if sink is not None else self._deliver,
      snapshot=lambda cut_off: _resumable_snapshot(self.conv, record, cut_off),
      # A child's transcript lives in its parent's record: nothing to commit.
      committable=(self.depth == 0 and self.storage is not None))
    return turn

  def _deliver(self, event):
    self.on_event(event)

  def run_turn(self, user_message, cancel=None, max_turns=None, turn=None):
    """Run one turn through its ``Turn``, and close the turn on the way out.

    The agent's slot is taken first: one live worker for each agent. Then
    every event, transcript change and save goes through the turn, so that
    once it is closed -- here, by a driver that gave up on this worker, or
    with the turn that launched it -- nothing more is published. The session
    states how the turn ended on ``turn.outcome``.

    A turn that is already closed when it gets here is not run: the agent is
    not asked for a response, nothing is published, and the outcome stays.

    A turn made here, because the caller passed none, is also settled here
    (its final commit made), and the slot is freed however the turn ended. A
    turn the caller made is left for the caller to settle. If taking the
    turn's snapshot fails, the caller gets the error, and the turn is closed
    all the same: settling it gives a failed commit.

    The approvals and questions of the turn belong to it as well. One that
    is still open when the turn ends -- e.g. a subprocess-death claude_agent
    turn whose ``_on_can_use_tool`` future never resolved -- is cancelled by
    the close.

    Parameters
    ----------
    user_message : Message
        The user's input message for this turn.
    cancel : CancelToken, optional
        Polled between events and tool dispatches. Ignored when ``turn`` is
        given, which has its own.
    max_turns : int, optional
        Safety cap for nested-agent loops. ``None`` means unbounded.
    turn : Turn, optional
        From ``new_turn`` or ``bind_turn``.

    Returns
    -------
    Message
        The final assistant message of the turn. For a turn closed before the
        call, a message with no content and the stop reason ``"cancelled"``.

    Raises
    ------
    RuntimeError
        If the agent already has a live worker. A driver checks that before
        it gets here; reaching this is a bug in the driver.
    """
    made_here = turn is None
    if made_here:
      turn = self.new_turn(cancel)
    slot = slot_for(self.agent)
    slot.take(turn)
    self.turn = turn
    self.cancel = turn.cancel
    self.approvals.attach(turn)
    record = turn.reply
    try:
      try:
        return self._run_turn(user_message, turn, max_turns)
      except TurnCancelled:
        # A cancel that unwinds out of the stream. What had streamed of the
        # aborted response is dropped, as it always was: only the committed
        # iterations remain, in the conversation and in what is saved.
        record.how = KIND_CANCELLED
        turn.publish(lambda: record.begin_response(None))
        raise
      except BaseException as exc:
        record.how = KIND_CRASHED
        record.crash = _said(exc)
        self._keep_reply_in_progress(turn)
        raise
    finally:
      try:
        turn.resume_point = self._resume_point()
        # Also when the stream raised: what was held is still delivered,
        # after whatever of the reply could be kept.
        self._deliver_held(turn)
      finally:
        try:
          turn.close(record.outcome())
        finally:
          # Also when that raised, for the turn's own snapshot or for one of
          # its children: the turn is closed then, and its worker returns.
          if made_here:
            try:
              if turn.settle() == FAILED:
                print("chat: the turn's final save failed: %s"
                      % turn.settle_error, file=self.log)
            finally:
              slot.free(turn)

  def _deliver_held(self, turn):
    """Deliver, in arrival order, the events held since a response's
    terminal event or error. Called once the response's message and its
    tool answers are in the transcript, so that a consumer acting on the end
    of the turn finds the turn whole."""
    record = turn.reply
    held, record.held = record.held, []
    for event in held:
      turn.emit(event)

  def _unanswered_reason(self, turn):
    """What a tool call is told when the turn ended before it had an
    answer. An error round says the error, and only a cancel says
    ``Cancelled by user.``"""
    record = turn.reply
    terminal = record.terminal
    if turn.cancel.is_set() or (terminal is not None and (
        terminal.finish == CANCELLED or terminal.stop_reason == "cancelled")):
      return "Cancelled by user."
    if terminal is None and record.error is not None:
      return record.error.message or "The turn ended on an error."
    return "Not run: the turn ended first."

  def _say(self, line):
    """One line in the session log, if that can be written: it may be on the
    disk that is full, and no turn ends for that."""
    try:
      print(line, file=self.log)
    except Exception:
      pass

  def _resume_point(self):
    """What is to be recorded as the conversation's resume id, as of now:
    asked for ``Turn.resume_point`` when a turn has run, and by a driver that
    saves a turn which its own commit did not carry. Not while a turn runs
    (``_record_running_session``).

    A backend that keeps a session (claude_agent) answers through
    ``resume_point()``. One that does not has no such call, and there is nothing
    to say for it: an id on record has gone already with the first of a reply
    (``_take``), and stays after a turn that had none. If the agent fails to
    answer, nothing is said either."""
    return self._ask_for_session("resume_point", "the agent's resume point")

  def _record_running_session(self):
    """Record as the conversation's resume id the session that the running
    turn is in, for the autosave that follows. The program can be killed any
    time after that, and the conversation is resumed from what was saved: the
    session on record has to be one that has this turn, also if it is the first
    one of the conversation or runs in another session than the one before.

    The agent says it through ``resume_point_in_turn()``, by the rule of
    ``Turn.resume_point``: ``(id,)`` is recorded, ``(None,)`` takes the id on
    record away, and ``None`` leaves it. A backend with no such call, or one
    that fails to answer, leaves it too. In memory only, and not once the turn
    is closed. The turn's commit goes by what the agent says at the end."""
    point = self._ask_for_session(
      "resume_point_in_turn", "the session of the turn")
    if point is not None:
      self.turn.publish(
        lambda: setattr(self.conv.meta, "agent_session_id", point[0]))

  def _ask_for_session(self, name, what):
    """The answer of the agent's method ``name``, a tuple of one item, or
    ``None`` if there is no such method or no such answer. A failure is said in
    the session log, as ``what`` that was not read."""
    ask = getattr(self.agent, name, None)
    if not callable(ask):
      return None
    try:
      point = ask()
    except Exception as exc:
      self._say("chat: %s was not read: %s" % (what, exc))
      return None
    return point if isinstance(point, tuple) and len(point) == 1 else None

  def _keep_reply_in_progress(self, turn):
    """An exception is ending the turn: put what had arrived of the reply
    into the conversation, with its open tool calls answered, so that every
    answer delivered is saved and the session can go on from it. A call that
    has a result keeps it; the others are answered with the error, as the
    turn's record has it (``crash``)."""
    record = turn.reply

    def keep():
      msg = record.msg
      if msg is not None and msg.content:
        self.conv.append(msg)
      record.msg = None
      if record.calls:
        self.conv.append(Message(
          role="user", timestamp=now(),
          content=_ordered_tool_result_blocks(
            record.calls, record.answered,
            "The turn ended on an error: %s" % record.crash)))
        record.calls, record.answered = [], []

    try:
      turn.publish(keep)
    except Exception as keep_exc:
      self._say("chat: the reply in progress was not kept: %s" % keep_exc)

  def _run_turn(self, user_message, turn, max_turns=None):
    """Append the user message and iterate the tool-use loop.

    The loop ends with a response that does not end a tool round (see
    ``_TurnRecord.dispatches``), on cancellation, or when the optional
    ``max_turns`` cap is hit. When the cap fires, a visible ``[Subagent stopped
    at turn cap (N)]`` marker is appended so the model (or a viewer) sees why
    the loop ended.

    Cancel handling: if the cancel token is set after a tool dispatch
    (``deny_and_stop``, or a Stop, which also cancels the approval or question
    the worker waits on), we do NOT ask the model for another response — we
    finalize the in-flight assistant message with ``stop_reason='cancelled'``
    and return.

    Each path out records how the turn ended on the turn's record.
    """
    cancel = turn.cancel
    record = turn.reply
    self._last_autosave = self._clock()            # reset mid-turn autosave
    self._last_checkpoint = None                   # floor is per-turn: a new
                                                   # turn's first iteration
                                                   # always writes
    turn.append(user_message)
    # Reconcile the conversation meta to the model/backend actually running
    # this turn. A conversation continued under a different model/backend
    # (e.g. relaunched with a new --model or --backend) then reflects the
    # current one; the per-message stamp preserves the full per-turn history.
    # Top-level only -- a subagent (depth>0) must not stamp the parent meta
    # with its own (possibly different) model/backend.
    if self.depth == 0:
      turn.publish(self._stamp_meta)
    iterations = 0
    while True:
      iterations += 1
      record.rounds = iterations
      response = self._collect_one_response(turn)
      if response is None:
        return self._closed_under_us()
      assistant_msg, tool_calls, answered, last_committed = response
      # An empty residual after a per-iteration commit (the turn ended right
      # on a tool result) must NOT be appended: persistable_prefix would trim
      # it on save, silently dropping the terminal stop_reason/usage riding
      # it. Fold both onto the last committed assistant (same object already
      # in conv.messages) instead -- usage only when present, never
      # clobbering with None. A tool_use-bearing or text residual, and any
      # turn with no commit (API backends; error-before-content), keeps the
      # existing append. The reply leaves the turn's record in the same step
      # it enters the conversation, so no snapshot holds it twice or not at
      # all.
      dispatches = record.dispatches()
      folded = (last_committed is not None
                and not assistant_msg.content
                and not dispatches)

      def land():
        if folded:
          if assistant_msg.stop_reason:
            last_committed.stop_reason = assistant_msg.stop_reason
          if assistant_msg.usage is not None:
            last_committed.usage = assistant_msg.usage
        else:
          self.conv.append(assistant_msg)
        record.msg = None

      turn.publish(land)

      if not dispatches:
        # The response did not end a tool round (one classifier decides,
        # events.classify_turn_done: the canonical finish, or the raw stop
        # reason of an older event). Nothing is dispatched after it and the
        # model is not asked again.
        # A tool_use can ride such an end. Two backends reach here:
        #   - claude_agent runs its OWN tool loop in the SDK subprocess, so its
        #     tool_use blocks arrive as ToolUseRequested and each real result as
        #     a ToolResultObserved that _accumulate has ALREADY turned into an
        #     answering tool_result in ``answered`` -- so those tools are never
        #     pending here; they are answered with their real result (not a bogus
        #     cancel that used to surface on resume). A tool_use with NO answer
        #     genuinely did not run (the turn was cancelled between its tool_use
        #     and its result) and is answered "Cancelled by user.".
        #   - Anthropic streams the tool_use block and only THEN surfaces a
        #     cancel (trailing TurnDone(stop_reason='cancelled')): nothing was
        #     observed, so every tool_use is answered "Cancelled by user.".
        # Either way the tool_uses must be answered, or the saved transcript
        # orphans them -> non-recoverable replay 400. (Backends that batch tool
        # calls only after their stream loop never reach this with tool_calls.)
        self._answer_pending_tool_uses(
          turn, tool_calls, self._unanswered_reason(turn), answered=answered)
        record.how = record.ended_without_a_boundary()
        # The reply and its tool answers are in the transcript: now the
        # terminal event, and whatever followed it.
        self._deliver_held(turn)
        return last_committed if folded else assistant_msg
      if cancel.is_set():
        # Cancel set AFTER a tool_use-stop response but before dispatch (the
        # narrower window where stop_reason stays 'tool_use'): answer the
        # pending tool_uses so the saved transcript isn't orphaned.
        self._answer_pending_tool_uses(turn, tool_calls, "Cancelled by user.")
        turn.publish(lambda: setattr(assistant_msg, "stop_reason", "cancelled"))
        record.how = KIND_CANCELLED
        # This return path emits no agent TurnDone (the last one said
        # finish='tool_use'), so consumers keying turn end on the terminal
        # event -- the GUI composer unlock, headless disposition, run_child's
        # incomplete_reason -- would wait forever. Synthesize it, using the
        # canonical CANCELLED defined beside TurnDone (phenix's finish module
        # re-exports it; qttbx must not import phenix). MUST stay AFTER the
        # appends above: a consumer may save on this event, and emitting first
        # would let it persist a conversation missing this turn's answers.
        turn.emit(TurnDone(stop_reason="cancelled", finish=CANCELLED))
        return assistant_msg

      if max_turns is not None and iterations >= max_turns:
        # Stopped at the turn cap before dispatching this turn's tool_uses:
        # answer them so the tool_use isn't orphaned, then the human-visible
        # cap marker.
        self._answer_pending_tool_uses(
          turn, tool_calls, "[Subagent stopped at turn cap (%d)]" % max_turns)
        turn.append(Message(
          role="user", timestamp=now(),
          content=[ContentBlock(type="text", data={
            "text": "[Subagent stopped at turn cap (%d)]" % max_turns})]))
        record.how = KIND_TURN_CAP
        return assistant_msg

      tool_result_msg = self._dispatch_and_build_results(tool_calls, cancel)
      # On a cancelled round too: no further request goes out in this turn,
      # but the note stays in the conversation and rides the next one.
      self._attach_round_note(tool_result_msg)

      def answer():
        self.conv.append(tool_result_msg)
        record.calls, record.answered = [], []

      turn.publish(answer)
      self._checkpoint_iteration()                 # per-iteration disk cadence

      # The cancel token may have been set during dispatch (deny_and_stop, or
      # a Stop while an approval or a question was waiting). Don't ask the
      # model for another response — that would either re-enter a cancelled
      # loop or, in FakeAgent tests, exhaust the scripted turns.
      if cancel.is_set():
        turn.publish(lambda: setattr(assistant_msg, "stop_reason", "cancelled"))
        record.how = KIND_CANCELLED
        # Same synthesized terminal as the pre-dispatch short-circuit above,
        # same ordering constraint: after this iteration's appends.
        turn.emit(TurnDone(stop_reason="cancelled", finish=CANCELLED))
        return assistant_msg

  def _closed_under_us(self):
    """What ``_run_turn`` returns when its turn was closed, by the driver or
    with its parent, before it could go on: nothing was appended and no
    request went out."""
    return Message(role="assistant", content=[], timestamp=now(),
                   stop_reason="cancelled")

  def _stamp_meta(self):
    active_model = getattr(self.agent, "model", None)
    if active_model:
      self.conv.meta.model = active_model
    active_backend = getattr(self.profile, "backend", None)
    if active_backend:
      self.conv.meta.backend = active_backend

  def _keeps_session(self):
    """Whether the agent's backend keeps a session that can be resumed, and so
    has a ``resume_point()`` to say which."""
    return callable(getattr(self.agent, "resume_point", None))

  def _attach_round_note(self, tool_result_msg):
    """Append the ``tool_round_note`` provider's note block, if any, to
    this round's tool-result message. See the constructor. Best-effort: the
    note is scaffolding around the tool results, and a failure computing it
    must not cost the round -- nor may a malformed one be persisted: a block
    with no string text, or of another type than text, is rejected by the
    API on every later request, and one without a readable stage is
    invisible to the history rule, so any of them is skipped with a log line
    like a raising provider."""
    provider = self.tool_round_note
    if provider is None:
      return
    from qttbx.widgets.chat.agent.conversation import note_stage
    try:
      note = provider(self.agent, self.conv.messages)
      if note is None:
        return
      text = note.data.get("text") if note_stage(note) is not None else None
      if getattr(note, "type", None) != "text" or \
         not isinstance(text, str) or not text.strip():
        raise ValueError("provider handed %r, not a staged text note block"
                         % (note,))
    except Exception as exc:
      self._say("chat: tool-round note skipped: %s" % exc)
      return
    tool_result_msg.content.append(note)

  def _maybe_autosave(self):
    """Throttled mid-turn persistence (top-level sessions only).

    Saves the turn's newest resumable snapshot -- the committed messages plus
    the in-progress assistant message -- at most once per
    ``autosave_interval_s``. Storage trims a snapshot that would end in an
    unanswered ``tool_use`` to the committed prefix, so a crash never freezes an
    un-resumable transcript on disk, and the index is left alone (see
    ``Turn.save_snapshot``). The session that the turn runs in is recorded
    first (``_record_running_session``). The save is the turn's: once the turn
    is closed it writes nothing.
    """
    if self.depth != 0 or self.storage is None:
      return
    now_t = self._clock()
    if now_t - self._last_autosave < self.autosave_interval_s:
      return
    self._last_autosave = now_t                    # throttle even if save raises
    self._record_running_session()
    try:
      self.turn.save_snapshot()
    except Exception as exc:
      self._say("chat: mid-turn autosave failed: %s" % exc)

  def _checkpoint_iteration(self):
    """Immediate (floored, unthrottled) persistence of a completed tool
    iteration -- the per-iteration disk cadence every backend shares. Same
    failure contract and depth gate as ``_maybe_autosave``, and the same record
    of the turn's session. Also advances the autosave clock so the throttled
    path doesn't double-write the snapshot it just wrote."""
    if self.depth != 0 or self.storage is None:
      return
    now_t = self._clock()
    if (self._last_checkpoint is not None
        and now_t - self._last_checkpoint < _CHECKPOINT_FLOOR_S):
      return
    self._last_checkpoint = now_t
    self._last_autosave = now_t
    self._record_running_session()
    try:
      self.turn.save_snapshot()
    except Exception as exc:
      self._say("chat: iteration checkpoint failed: %s" % exc)

  def _new_assistant_msg(self):
    """A fresh in-progress assistant message stamped with the model (from the
    agent), backend (from the profile), and verbose flag (from the session)
    producing this turn.

    The model here is the one REQUESTED. A backend that reports which model
    actually answered (``observed_model``) overwrites it as the response
    streams; see ``_collect_one_response``.
    """
    return Message(role="assistant", content=[], timestamp=now(),
                   model=getattr(self.agent, "model", None),
                   backend=getattr(self.profile, "backend", None),
                   verbose=self.verbose)

  def _collect_one_response(self, turn):
    record = turn.reply
    # ``last``: the newest assistant message a per-iteration commit put into
    # the conversation. ``now``: one was committed by the event just taken.
    committed = {"last": None, "now": False}
    fresh = self._new_assistant_msg()
    if not turn.publish(lambda: record.begin_response(fresh)):
      return None                      # closed: the model is not asked again
    for event in self.agent.stream_turn(
        self.conv, self.tools.specs(), turn.cancel):
      # Events before the response's first terminal or error are delivered
      # as they arrive, boundaries included. From then on they are held, and
      # delivered in order once the reply is in the transcript.
      if record.ended() or isinstance(event, AgentError) or (
          isinstance(event, TurnDone)
          and classify_turn_done(event) == TERMINAL):
        record.held.append(event)
      else:
        turn.emit(event)
      # An image's bytes are stored outside the turn's lock, which is never
      # held across file I/O, and not at all once the turn is closed.
      image = None
      if isinstance(event, ImageEmitted) \
         and turn.state in (RUNNING, CANCELLING):
        image = self._store_image(event)
      turn.publish(lambda: self._take(record, event, image, committed))
      if committed["now"]:
        committed["now"] = False
        self._checkpoint_iteration()
      # Throttled mid-turn checkpoint -- ONLY on content events. Never on the
      # terminal TurnDone, whose response is about to be appended whole.
      if isinstance(event, _CONTENT_EVENT_TYPES):
        self._maybe_autosave()
    return record.msg, record.calls, record.answered, committed["last"]

  def _store_image(self, event):
    """Store the bytes of an emitted image, and make the block it gets in the
    reply.

    An image that cannot be stored -- in a directory that cannot be written,
    or on a full disk -- is lost to the reply, and nothing else is.

    Returns
    -------
    ContentBlock
        The image, by reference; or, if its bytes could not be stored, a text
        block that says so and why (``is_image_stand_in``).
    """
    try:
      stored = self.storage.store_attachment(
        self.attachment_conv_id, event.data, event.mime)
    except Exception as exc:
      why = " ".join(_said(exc).split())
      self._say("chat: an image was not kept: %s" % why)
      return ContentBlock(type="text", data={
        "text": "[image not kept: %s]" % why, _IMAGE_NOT_KEPT_KEY: True})
    return ContentBlock(type="image", data={
      "attachment_sha256": stored.sha256, "mime": event.mime,
      "caption": event.caption})

  def _take(self, record, event, image, committed):
    """Fold one event into the reply in progress, and commit a completed
    tool iteration of a backend that runs its own loop. Runs under the turn's
    lock, so it only changes memory."""
    _accumulate(record.msg, event, record.calls, record.answered, image)
    if record.msg.content and self.depth == 0 and not self._keeps_session():
      # A session on record is of an earlier turn, on another backend, and
      # lacks this reply however the turn ends: resumed from it, the model
      # would not know of it. So the id goes in the same step, and no save has
      # any of the reply beside it: the program can be killed before the turn's
      # commit. A prompt that gets no answer, for a wrong key say, is not worth
      # the session, and leaves the id.
      self.conv.meta.agent_session_id = None
    record.note(event)
    # Record the model that actually ANSWERED, when the backend reports one.
    # `agent.model` is what we ASKED for, and on a backend that can switch
    # models inside a conversation (claude_agent's /model) the two diverge:
    # the stamp applied when this message was created would then name a
    # model that did not produce it. Applied with each event, so a
    # per-iteration commit already carries the corrected value.
    #
    # Deliberately one-way. `observed_model` never flows back into
    # `agent.model`: a request configured with the alias "opus" comes back
    # reporting a resolved dated id, and feeding that back would silently
    # pin the version the alias exists to avoid.
    observed = getattr(self.agent, "observed_model", None)
    if observed:
      record.msg.model = observed
      if self.depth == 0:
        self.conv.meta.model = observed
    # A backend that runs its OWN tool loop (claude_agent) streams the whole
    # multi-iteration turn through one stream_turn call. Commit each
    # completed iteration -- every pending tool_use answered by an observed
    # result -- as the same (assistant, tool_results) message pair the API
    # loop appends, so the persisted shape is backend-uniform and the
    # checkpoint that follows gives claude_agent the same per-iteration disk
    # cadence. API backends never emit ToolResultObserved, so this branch
    # cannot fire for them.
    if isinstance(event, ToolResultObserved) and record.calls:
      answered_ids = set(b.data.get("tool_use_id") for b in record.answered)
      if all(c.id in answered_ids for c in record.calls):
        msg = record.msg
        msg.stop_reason = "tool_use"
        self.conv.append(msg)
        self.conv.append(Message(
          role="user", timestamp=now(),
          content=_ordered_tool_result_blocks(
            record.calls, record.answered, "Result not observed.")))
        committed["last"] = msg
        committed["now"] = True
        record.msg, record.calls, record.answered = (
          self._new_assistant_msg(), [], [])

  # ---- tool dispatch -------------------------------------------------------

  def _dispatch_and_build_results(self, tool_calls, cancel):
    """Run the calls of one tool round in order.

    The result of each call goes onto the turn's record when that call
    returns, and into the conversation when the whole batch has: a turn that
    is cut off in a later call is saved with the results it has by then.

    Returns
    -------
    Message
        Every result, in the order of the calls. The caller appends it.
    """
    turn = self.turn
    record = turn.reply
    batch_id = _new_id("b_") if len(tool_calls) > 1 else None
    result_blocks = []

    def finished(block):
      result_blocks.append(block)
      turn.publish(lambda: record.answered.append(block))

    for call in tool_calls:
      if cancel.is_set():
        finished(_tool_error_block(
          call.id, "Cancelled before dispatch"))
        continue

      try:
        decision = self._resolve_and_approve(call, batch_id)
      except TurnCancelled:
        finished(_tool_error_block(
          call.id, "Cancelled by user"))
        continue

      if decision in ("deny", "deny_and_stop"):
        finished(_tool_error_block(
          call.id, "Denied by user policy"))
        # NOT recorded here. `_resolve_and_approve` reports the one denial it
        # settles WITHOUT opening a request, and the coordinator reports the
        # ones it decides inside `open` -- so each denial is recorded exactly
        # once, by the layer that made it, with the reason that layer knows.
        # Recording here as well counted every unanswerable 'ask' twice (once
        # in `_HeadlessApprovals.open`, once here) and labeled the second copy
        # "tool policy", which is the one thing it was not: for a child the
        # difference between "your profile denies this tool" and "this tool
        # needed an approval and a child has nobody to give one" is the
        # difference between editing a policy and not spawning that way at all.
        if decision == "deny_and_stop":
          turn.request_cancel("deny_and_stop")
        continue

      # A cancel can also arrive while the approval is decided: with a policy
      # that allows the tool nothing waits, so nothing raises.
      if cancel.is_set():
        finished(_tool_error_block(
          call.id, "Cancelled before dispatch"))
        continue

      try:
        handler_result = self._invoke_tool(call, cancel)
        # In here as well: a result that has no JSON form is an error of the
        # tool that returned it, and not of the turn.
        blocks = self._to_canonical_content_blocks(handler_result)
      except TurnCancelled:
        finished(_tool_error_block(
          call.id, "Cancelled during execution"))
        continue
      except Sorry as e:
        finished(_tool_error_block(call.id, _said(e)))
        continue
      except Exception as e:
        self._say("Tool '%s' raised: %s" % (call.name, _said(e)))
        finished(_tool_error_block(
          call.id, "Tool error: %s" % _said(e)))
        continue

      # Honor a handler result that carries its own is_error (an MCP
      # McpToolResult flags failures with is_error=True instead of raising,
      # so a failed MCP tool must reach the model + UI as an error, not a
      # success). Builtin/skill results are str/bytes/dict with no is_error
      # attribute, so they default to False -- their failures already arrive
      # as Sorry/Exception and were turned into _tool_error_block above.
      is_error = bool(getattr(handler_result, "is_error", False))
      finished(ContentBlock(type="tool_result", data={
        "tool_use_id": call.id,
        "content": blocks,
        "is_error": is_error,
      }))

    turn.emit(ToolResultsBatched(blocks=result_blocks))
    return Message(role="user", content=result_blocks, timestamp=now())

  def _answer_pending_tool_uses(self, turn, tool_calls, reason, answered=None):
    """Append one user message answering every tool_use of the just-ended turn.

    A turn that ends right after an assistant tool_use block -- Stop pressed
    before dispatch, the subagent turn-cap, or a claude_agent turn (which runs
    tools in its SDK subprocess) -- must not leave an UNMATCHED tool_use in the
    saved transcript: on the next turn that transcript is replayed verbatim, and
    an assistant tool_use with no following tool_result is a non-recoverable
    provider 400 (anthropic / openai / portkey / gemini) that permanently breaks
    the conversation. (claude_agent resumes via its SDK session and is immune
    to the 400, but an unanswered tool_use would still be trimmed off the saved
    transcript by ``persistable_prefix`` and lost from the rebuilt view.)

    ``answered`` is the ordered list of tool_result blocks ``_accumulate``
    already built from this turn's observed results (claude_agent tools that
    actually ran, each carrying its real content + is_error). A tool_use with no
    answer genuinely did not run -- a pre-dispatch cancel, a mid-turn cancel
    before its result arrived, or the turn cap -- and gets an is_error result
    carrying ``reason``. Blocks are emitted in tool_use order. No-op when there
    is nothing to answer.
    """
    blocks = _ordered_tool_result_blocks(tool_calls, answered, reason)
    record = turn.reply

    def answer():
      if blocks:
        self.conv.append(Message(role="user", timestamp=now(), content=blocks))
      record.calls, record.answered = [], []

    turn.publish(answer)

  def _resolve_and_approve(self, call, batch_id):
    policy = self.policy.resolve(call.name)
    # A tool that opted out of standing approval (allow_remember=False -- the
    # coot force-close) ALWAYS confirms via a card, regardless of a permissive
    # tool_policy. Scoped to the opt-out flag, NOT risk, so a destructive tool
    # that still offers "Always allow" keeps it. Even the blanket --auto-approve
    # honors this floor (the chat window shows the card for an allow_remember=
    # False tool rather than auto-approving it).
    if policy == "allow" and not self.tools.allow_remember_of(call.name):
      policy = "ask"
    if policy == "deny":
      # Settled without opening a request, so the coordinator would never hear
      # of it from `open`: reported here instead, once, by the layer that made
      # the decision. Without this a subagent refused every tool by POLICY
      # (rather than by an unanswerable 'ask') left an empty denial record and
      # came back reading like a clean review. No-op for a depth-0 session --
      # see ApprovalCoordinator.record_denial.
      self.approvals.record_denial(call.name, "tool policy")
      return "deny"
    if policy == "allow":
      return "approve"
    # policy == "ask"
    req = ToolApprovalRequest(
      request_id=_new_id("r_"),
      tool_name=call.name,
      tool_source=self.tools.source_of(call.name) or "builtin",
      input=call.input,
      risk=self.tools.risk_of(call.name),
      batch_id=batch_id,
      allow_remember=self.tools.allow_remember_of(call.name),
    )
    response = self._await_approval(req)
    if response.decision == "approve":
      return "approve"
    return response.decision

  def record_approval_remember(self, response):
    """Persist a remember='tool' choice for an API-backend approval by wiring the
    tool name kept with the request, the registry opt-out recheck, and the
    policy's session-allow set into the shared ``record_tool_remember`` contract
    (the same one ``ClaudeAgent.submit_approval`` uses). No-op for claude_agent,
    which opens its requests without a tool name, and for a request whose turn
    is closed. Called by the runner on the GUI thread BEFORE the coordinator
    resolves the future; the name is kept while the turn is cancelling, so a
    click racing a cancel still records it."""
    record_tool_remember(
      response,
      tool_name_of=self.approvals.tool_name_of,
      allow_remember=self.tools.allow_remember_of,
      remember=self.policy.allow_tool_for_session)

  def _await_approval(self, req):
    """Block the worker until a decision arrives.

    Opens ``req`` on the turn, through the shared coordinator, and waits on
    its future. A click on an earlier turn's card cannot answer it; a cancel
    or the close of the turn cancels it.

    Raises
    ------
    TurnCancelled
        If the turn is cancelled before a decision arrives.
    """
    import concurrent.futures
    # A Stop that lands between the dispatch loop's cancel check and here is
    # handled inside open(): a turn that is no longer running gives a
    # pre-cancelled future without surfacing a card, so fut.result() unwinds
    # into TurnCancelled at once instead of parking on a future a Stop passed.
    fut = self.approvals.open(req, self.turn.emit, tool_name=req.tool_name)
    try:
      return fut.result()
    except concurrent.futures.CancelledError:
      raise TurnCancelled()

  def _await_question_answer(self, request_id, questions):
    """Ask the user, and block the worker until the answers arrive.

    The API-backend counterpart of ``ClaudeAgent``'s SDK ask-user tool. Opens
    the question on the turn, which delivers the ``AskUserQuestionRequested``,
    and waits on its future. An answer to an earlier turn's question cannot
    reach it; a cancel or the close of the turn cancels it. A turn that is no
    longer running refuses the question: no card is shown and nothing waits.

    Parameters
    ----------
    request_id : str
        Identifier correlating this request with the answers delivered
        back through ``submit_question_answer``.
    questions : list of dict
        The model's question specs (``question`` / ``options`` / ...).

    Returns
    -------
    object
        The answers object the GUI delivered.

    Raises
    ------
    TurnCancelled
        If the turn is cancelled before the answers arrive.
    """
    import concurrent.futures
    from qttbx.widgets.chat.agent.events import AskUserQuestionRequested
    turn = self.turn
    event = AskUserQuestionRequested(
      request_id=request_id, questions=list(questions or []))

    def emit():
      turn.reply.question_id = request_id
      turn.emit(event)

    try:
      return turn.open_interaction(request_id, emit).result()
    except concurrent.futures.CancelledError:
      raise TurnCancelled()

  def submit_question_answer(self, request_id, answers):
    """Deliver the user's answers to a waiting ``phenix_ask_user_question``.

    Called from the GUI thread (via the runner) when the user submits a
    QuestionCard. Wakes the worker waiting in ``_await_question_answer``.

    Parameters
    ----------
    request_id : str
        Identifier of the question.
    answers : object
        The user's answers to deliver to the waiting handler.

    Returns
    -------
    bool
        ``True`` iff this question is pending on the current turn, which then
        gets the answers. ``False`` when no turn was run, for an id that is
        not a question of this turn, and for a question already answered or
        cancelled.
    """
    turn = self.turn
    if turn is None or request_id != turn.reply.question_id:
      return False
    return turn.resolve_interaction(request_id, answers)

  def _invoke_tool(self, call, cancel):
    source = self.tools.source_of(call.name) or ""
    if source == "builtin":
      return self.tools.invoke_builtin(
        call.name, call.input,
        cancel=cancel, session=self, tool_use_id=call.id)
    if source == "skill":
      return self.tools.invoke_skill(call.name, call.input)
    if source.startswith("mcp:"):
      return self.tools.invoke_mcp(call.name, call.input, cancel=cancel)
    raise Sorry("Unknown tool source for '%s'" % call.name)

  def _to_canonical_content_blocks(self, result):
    # Function-scope import: avoid pulling mcp_client into the import graph
    # for sessions that never see an MCP result (MCP is optional).
    from qttbx.widgets.chat.agent.mcp_client import (
      McpToolResult, _mcp_item_to_block)
    if isinstance(result, McpToolResult):
      return [_mcp_item_to_block(item) for item in result.content]
    if isinstance(result, bytes):
      return [ContentBlock(type="text", data={
        "text": result.decode("utf-8", errors="replace")})]
    if isinstance(result, str):
      return [ContentBlock(type="text", data={"text": result})]
    return [ContentBlock(type="text", data={
      "text": json.dumps(result, indent=2, default=str)})]


# ---- module helpers --------------------------------------------------------

def _accumulate(msg, event, tool_calls, answered, image):
  """Fold one event into ``msg``. Memory only: an emitted image's bytes were
  stored by the caller, which passes the ``image`` block to add for it (see
  ``AgentSession._store_image``), and ``None`` with any other event."""
  if isinstance(event, TextDelta):
    _append_text(msg, event.text)
  elif isinstance(event, Thinking):
    _append_thinking(msg, event.text, event.signature)
  elif isinstance(event, ToolUseRequested):
    msg.content.append(ContentBlock(type="tool_use", data={
      "id": event.id, "name": event.name, "input": event.input}))
    tool_calls.append(event)
  elif isinstance(event, ToolResultObserved):
    # A backend that runs its OWN tool loop (claude_agent, in an SDK subprocess)
    # reports each executed result here instead of the session dispatching it.
    # The matching tool_use rode in as a ToolUseRequested (pending in tool_calls)
    # but the turn ends 'end_turn' (not 'tool_use'), so build its answering
    # tool_result NOW -- carrying the observed is_error -- into ``answered``.
    # run_turn appends these as the tool_use's real answer, so the tool is never
    # left pending to be fabricated as a "Cancelled by user." error on resume.
    answered.append(ContentBlock(type="tool_result", data={
      "tool_use_id": event.tool_use_id,
      "content": _observed_content_blocks(event.content),
      "is_error": bool(getattr(event, "is_error", False))}))
  elif isinstance(event, ServerToolUsed):
    # API-executed; no dispatch needed. Persist for the bubble + replay.
    msg.content.append(ContentBlock(type="server_tool_use", data={
      "id": event.id, "name": event.name, "input": event.input}))
  elif isinstance(event, ServerToolResult):
    msg.content.append(ContentBlock(type="server_tool_result", data={
      "tool_use_id": event.tool_use_id, "content": event.content}))
  elif isinstance(event, ImageEmitted):
    if image is not None:
      msg.content.append(image)
  elif isinstance(event, TokenUsageEvent):
    msg.usage = event.to_stored()
  elif isinstance(event, TurnDone):
    msg.stop_reason = event.stop_reason
  elif isinstance(event, AgentError):
    # Error events are surfaced via on_event by the caller; we also stop
    # accumulating into this assistant message by not appending content.
    pass


def _append_text(msg, text):
  last = msg.content[-1] if msg.content else None
  if last is not None and last.type == "text" and not is_image_stand_in(last):
    last.data["text"] += text
  else:
    msg.content.append(ContentBlock(type="text", data={"text": text}))


def _append_thinking(msg, text, signature):
  """Accumulate thinking into the open block, or start a new one.

  A block is OPEN while it has no signature: text appends to it, and a
  signature-only event signs it. A signed block is closed -- the signature
  arrives last and signs exactly that text, so thinking that streams after
  it (anthropic's adjacent blocks under interleaved thinking; two blocks in
  one CLI AssistantMessage) starts a new block. Merging across a signature
  would replay one block whose text no longer matches it, a 400.
  """
  last = msg.content[-1] if msg.content else None
  if last is not None and last.type == "thinking" \
     and not last.data.get("signature"):
    last.data["text"] += text
    if signature:
      last.data["signature"] = signature
  else:
    msg.content.append(ContentBlock(type="thinking", data={
      "text": text, "signature": signature or ""}))


def _tool_error_block(tool_use_id, message):
  return ContentBlock(type="tool_result", data={
    "tool_use_id": tool_use_id,
    "content": [ContentBlock(type="text", data={"text": message})],
    "is_error": True,
  })


def _ordered_tool_result_blocks(tool_calls, answered, fallback_reason):
  """The answering tool_result blocks for ``tool_calls``, in tool_use order:
  each call's block from ``answered`` when there is one, else an is_error
  block carrying ``fallback_reason``.

  ``answered`` holds the results there are so far, whoever ran the tools: the
  session's own dispatch, or a backend's loop whose results were observed.
  Single assembly, so that these cannot drift: the per-iteration commit,
  ``_answer_pending_tool_uses``, the snapshot of a turn that is cut off, and
  what is kept of one that an exception ends."""
  by_id = {}
  for b in answered or []:
    by_id[b.data.get("tool_use_id")] = b
  return [by_id.get(c.id) or _tool_error_block(c.id, fallback_reason)
          for c in tool_calls]


def _is_binary_block(item):
  """True for a content block reduced to a compact ``[<type>]`` placeholder
  rather than JSON-inlined: any image (regardless of source), or any block with
  a base64 ``source`` (a document / PDF, ...). Keeps a multi-MB base64 blob out
  of the persisted transcript; an image is placeholdered even when url-sourced,
  since its bytes are not needed in a text transcript."""
  if item.get("type") == "image":
    return True
  source = item.get("source")
  return isinstance(source, dict) and source.get("type") == "base64"


def _observed_content_blocks(content):
  """Canonical tool_result content blocks from a claude_agent observed result.

  The SDK surfaces a tool result's content as a plain string, a list of
  Anthropic content dicts (text / image / document / tool_reference / ...), or
  None. Text is preserved verbatim; a base64-bearing block (image, document,
  ...) is reduced to a compact ``[<type>]`` placeholder -- so the persisted
  transcript stays text-sized and never inlines a base64 blob (the bytes are
  re-derivable from the claude_agent transcript on resume; images are also
  surfaced live via ImageEmitted). Any other structured item is JSON-encoded,
  and an empty or None result becomes a single empty text block.
  """
  if content is None:
    return [ContentBlock(type="text", data={"text": ""})]
  if isinstance(content, str):
    return [ContentBlock(type="text", data={"text": content})]
  if isinstance(content, list):
    blocks = []
    for item in content:
      if isinstance(item, dict) and item.get("type") == "text":
        blocks.append(ContentBlock(type="text",
                                   data={"text": item.get("text", "")}))
      elif isinstance(item, dict) and _is_binary_block(item):
        blocks.append(ContentBlock(
          type="text", data={"text": "[%s]" % (item.get("type") or "binary")}))
      else:
        blocks.append(ContentBlock(type="text",
                                   data={"text": json.dumps(item, default=str)}))
    return blocks or [ContentBlock(type="text", data={"text": ""})]
  return [ContentBlock(type="text",
                       data={"text": json.dumps(content, default=str)})]

"""``AgentSession`` and the turn it runs.

``run_turn`` routes every event, transcript change and save through a
``Turn`` and closes it on the way out. A caller that passes no turn gets one
made, settled and released for it; a driver that made the turn settles it
itself. The session states how the turn ended on ``Turn.outcome``.
"""

import dataclasses
import errno
import io
import json
import os
import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path

from libtbx.utils import Sorry, format_cpu_times, null_out
from qttbx.regression.chat_test_support import hold_conversation
from qttbx.widgets.chat.agent.base import Agent, ToolSpec
from qttbx.widgets.chat.agent.conversation import (
  ContentBlock, Conversation, Message, now)
from qttbx.widgets.chat.agent.errors import (
  AgentError, CancelToken, TurnCancelled)
from qttbx.widgets.chat.agent.events import (
  BOUNDARY, CLEAN, TERMINAL, AskUserQuestionRequested, ImageEmitted,
  ServerToolUsed, TextDelta, Thinking, TokenUsage, ToolResultObserved,
  ToolResultsBatched, ToolUseRequested, TurnDone, classify_turn_done)
from qttbx.widgets.chat.agent.profile import Profile
from qttbx.widgets.chat.agent.session import AgentSession
from qttbx.widgets.chat.agent import session as session_module
from qttbx.widgets.chat.agent import storage as storage_module
from qttbx.widgets.chat.agent.storage import ConversationStorage
from qttbx.widgets.chat.agent.tools import (
  ToolApprovalRequest, ToolApprovalResponse, ToolPolicy, ToolRegistry,
  register_ask_user_question)
from qttbx.widgets.chat.agent.turn import (
  CANCELLING, CLOSED, COMMITTED, FAILED, KIND_ABANDONED, KIND_CANCELLED,
  KIND_CRASHED, KIND_FINISHED, KIND_NO_TERMINAL_EVENT, KIND_PROVIDER_ERROR,
  KIND_TURN_CAP, NOT_APPLICABLE, RUNNING, SETTLED, Turn, TurnOutcome,
  slot_for, undrained_turns)


class _Scripted(Agent):
  """Replays one list of events for each response it is asked for. A
  callable in a script is called and yields nothing; an exception is raised."""
  name = "fake"
  model = "fake"

  def __init__(self, scripts):
    self.scripts = list(scripts)
    self.calls = 0

  def stream_turn(self, conversation, tools, cancel):
    if self.calls >= len(self.scripts):
      raise RuntimeError("scripted agent: asked for a response it has not got")
    script = self.scripts[self.calls]
    self.calls += 1
    for item in script:
      if isinstance(item, BaseException):
        raise item
      if callable(item):
        item()
        continue
      yield item

  def resolve_credentials(self, cli_override=None):
    return "k"

  def credentials_dialog_class(self):
    return object


class _Gate:
  """A point in a script where the worker waits to be let go."""

  def __init__(self):
    self.reached = threading.Event()
    self.release = threading.Event()

  def __call__(self):
    self.reached.set()
    assert self.release.wait(30), "the gate was never released"


def _session(scripts, agent=None, storage=None, depth=0, policy="allow",
             log=None):
  """A session in a scratch project. It holds its conversation, as a driver's
  does, unless the caller passes the storage; a child (``depth``) holds
  none."""
  tmp = tempfile.mkdtemp()
  owner = storage is None and depth == 0
  if storage is None:
    storage = ConversationStorage(Path(tmp), log=null_out())
  conv = Conversation.new(profile_name="fake", model="fake")
  session = AgentSession(
    agent=agent if agent is not None else _Scripted(scripts),
    conversation=conv, storage=storage,
    tools=ToolRegistry(log=null_out()), policy=ToolPolicy(default=policy),
    profile=Profile(name="fake", model="fake"), depth=depth,
    log=log if log is not None else null_out())
  if owner:
    hold_conversation(session=session)
  return session, tmp


def _user(text="hi"):
  return Message(role="user", timestamp=now(),
                 content=[ContentBlock(type="text", data={"text": text})])


def _texts(conv):
  out = []
  for m in conv.messages:
    for b in m.content:
      if b.type == "text":
        out.append((m.role, b.data["text"]))
      elif b.type == "tool_use":
        out.append((m.role, "tool_use:" + b.data["id"]))
      elif b.type == "tool_result":
        out.append((m.role, "tool_result:%s:%s" % (
          b.data["tool_use_id"], b.data["content"][0].data["text"])))
  return out


def _echo_tool(session, name="echo", handler=None):
  session.tools.register_builtin(
    spec=ToolSpec(name=name, description="d", input_schema={"type": "object"}),
    handler=handler or (
      lambda name, input, cancel, session, tool_use_id: "ok"),
    risk="read")


_ANSWER = [TextDelta(text="answer"), TurnDone(stop_reason="end_turn",
                                              finish=CLEAN)]
_TOOL_ROUND = [ToolUseRequested(id="t1", name="echo", input={}),
               TurnDone(stop_reason="tool_use", finish="tool_use")]


def exercise_run_turn_makes_closes_and_settles_its_own_turn():
  session, tmp = _session([_ANSWER])
  try:
    events = []
    session.on_event = events.append
    final = session.run_turn(_user(), CancelToken())
    assert final.stop_reason == "end_turn"
    turn = session.turn
    assert turn.state == SETTLED and turn.settle_result == COMMITTED
    assert turn.conv_id == session.conv.meta.id
    assert turn.outcome.kind == KIND_FINISHED and turn.outcome.finish == CLEAN
    assert turn.outcome.rounds == 1 and turn.outcome.driver_cancel == ""
    assert slot_for(session.agent).ready() and turn.drained
    assert [type(e).__name__ for e in events] == ["TextDelta", "TurnDone"]
    saved = session.storage.load(session.conv.meta.id)
    assert _texts(saved) == [("user", "hi"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def _fails(exc):
  def fail(*args, **kwds):
    raise exc
  return fail


def exercise_a_close_that_raises_still_settles_the_turn_run_turn_made():
  """The close of a child of the turn fails. The caller of ``run_turn`` gets
  that error, whichever it is; the turn is over all the same, its reply is
  saved, and the agent takes the next one."""
  for failed in (RuntimeError("no snapshot"), KeyboardInterrupt()):
    def launch():
      child = Turn(session.conv.meta.id, parent=session.turn)
      child.bind(snapshot=_fails(failed))

    session, tmp = _session([[launch] + _ANSWER, _ANSWER])
    try:
      try:
        session.run_turn(_user())
      except BaseException as e:
        assert e is failed, repr(e)
      else:
        raise AssertionError("nobody hears of the child")
      turn = session.turn
      assert turn.state == SETTLED, (repr(failed), turn.state)
      assert turn.settle_result == COMMITTED, turn.settle_error
      assert slot_for(session.agent).ready(), "the agent takes no more turns"
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"), ("assistant", "answer")]
      session.run_turn(_user("again"))
      assert session.turn is not turn and session.turn.state == SETTLED
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"), ("assistant", "answer"),
        ("user", "again"), ("assistant", "answer")]
    finally:
      shutil.rmtree(tmp)


def exercise_a_turn_whose_own_snapshot_fails_is_settled_as_failed():
  """The caller gets that failure and not a complaint about the settling. The
  turn is over: its commit failed, which the log says, the turn is drained,
  and another one runs on the agent."""
  log = io.StringIO()
  session, tmp = _session([_ANSWER, _ANSWER], log=log)
  failed = RuntimeError("no snapshot")
  real = session_module._resumable_snapshot
  session_module._resumable_snapshot = _fails(failed)
  try:
    try:
      session.run_turn(_user())
    except RuntimeError as e:
      assert e is failed, repr(e)
    else:
      raise AssertionError("the failure was swallowed")
    finally:
      session_module._resumable_snapshot = real
    turn, slot = session.turn, slot_for(session.agent)
    assert turn.state == SETTLED, turn.state
    assert turn.outcome.kind == KIND_FINISHED, turn.outcome
    assert (turn.settle_result, turn.settle_error) == (
      FAILED, "no snapshot"), (turn.settle_result, turn.settle_error)
    assert "final save failed: no snapshot" in log.getvalue(), log.getvalue()
    assert slot.turn is None, "the slot still names the turn"
    assert turn.drained and turn not in undrained_turns(), (
      "its worker is still waited for")
    session.run_turn(_user("again"))
    assert session.turn is not turn and session.turn.state == SETTLED
    assert slot.ready()
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer"),
      ("user", "again"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def exercise_a_driver_whose_turn_has_no_snapshot_gets_its_agent_back():
  """A driver starts its next turn once the last one is settled, so one that
  could not be settled would be the agent's last."""
  session, tmp = _session([_ANSWER, _ANSWER])
  slot = slot_for(session.agent)
  try:
    turn = session.new_turn()
    turn.bind(snapshot=_fails(RuntimeError("no snapshot")))
    try:
      session.run_turn(_user(), turn=turn)
    except RuntimeError as e:
      assert "no snapshot" in str(e), e
    else:
      raise AssertionError("the failure was swallowed")
    assert turn.state == CLOSED and turn.outcome.kind == KIND_FINISHED
    assert turn.settle() == FAILED and turn.settle_error == "no snapshot"
    slot.free(turn)
    assert slot.ready(), "the agent takes no more turns"
    # The reply is in the conversation, and the next turn saves it.
    second = session.new_turn()
    session.run_turn(_user("again"), turn=second)
    assert second.settle() == COMMITTED
    slot.free(second)
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer"),
      ("user", "again"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def exercise_a_failed_save_that_cannot_be_logged_gives_the_agent_back():
  """The log can be closed by then. What it raises reaches the caller, and
  the next turn runs."""
  log = io.StringIO()
  session, tmp = _session([_ANSWER, _ANSWER], log=log)
  real = session.storage.save_snapshot
  session.storage.save_snapshot = _fails(OSError("disk full"))
  log.close()
  try:
    try:
      session.run_turn(_user())
    except ValueError as e:
      assert "closed file" in str(e), e
    else:
      raise AssertionError("the log was not written to")
    finally:
      session.storage.save_snapshot = real
    assert session.turn.settle_result == FAILED, session.turn.settle_result
    assert slot_for(session.agent).ready(), "the agent takes no more turns"
    session.run_turn(_user("again"))
    assert session.turn.settle_result == COMMITTED
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_in_a_project_that_cannot_be_written_shows_no_failure():
  """A project directory that cannot be written is one the program runs in:
  it saves nothing. A turn there settles ``not_applicable``, and neither its
  autosaves nor its end report a failed save."""
  name = "exercise_a_turn_in_a_project_that_cannot_be_written_shows_no_failure"
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: %s: needs POSIX permissions and a user other than root"
          % name)
    return
  tmp = tempfile.mkdtemp()
  log = io.StringIO()
  storage = ConversationStorage(Path(tmp), log=null_out())
  session, other = _session([_ANSWER], storage=storage, log=log)
  shutil.rmtree(other)
  session.autosave_interval_s = 0.0              # an autosave at each event
  os.chmod(tmp, 0o500)
  try:
    status, lease = storage.first_save(session.conv)
    assert lease is not None and lease.unwritable, (status, lease)
    session.lease = lease
    final = session.run_turn(_user())
    assert final.stop_reason == "end_turn"
    turn = session.turn
    assert turn.state == SETTLED
    assert turn.settle_result == NOT_APPLICABLE, (
      turn.settle_result, turn.settle_error)
    assert turn.settle_error == ""
    assert "save failed" not in log.getvalue(), log.getvalue()
    assert _texts(session.conv) == [("user", "hi"), ("assistant", "answer")]
    assert not (Path(tmp) / ".phenix_agent").exists()
    assert slot_for(session.agent).ready()
  finally:
    os.chmod(tmp, 0o700)
    shutil.rmtree(tmp)


class _FullLog(io.StringIO):
  """A log on a disk that is full. ``tried`` has what it was given."""

  def __init__(self):
    super().__init__()
    self.tried = []

  def write(self, text):
    self.tried.append(text)
    raise OSError(errno.ENOSPC, "No space left on device")


class _ClosedLog(io.StringIO):
  """A log that the program has closed. ``tried`` has what it was given."""

  def __init__(self):
    super().__init__()
    self.tried = []
    self.close()

  def write(self, text):
    self.tried.append(text)
    return super().write(text)                   # a ValueError


def exercise_an_image_that_cannot_be_stored_costs_no_more_than_the_image():
  """Its place in the reply is taken by a text block that says it was not kept
  and why. The words before and after it are kept as they came, the session
  log has one line for it, and the turn ends as any other: also when the log
  cannot be written either, being on the same full disk."""
  for failed, why, log in (
      (PermissionError(errno.EACCES, "Permission denied"),
       "[Errno %d] Permission denied" % errno.EACCES, io.StringIO()),
      (OSError("no space\nleft"), "no space left", io.StringIO()),
      (ValueError(" \n"), "ValueError", io.StringIO()),
      (OSError("no space"), "no space", _FullLog())):
    session, tmp = _session(
      [[TextDelta(text="see"), _IMAGE, TextDelta(text=" and"),
        TextDelta(text=" more")] + _ANSWER[1:], _ANSWER], log=log)
    try:
      events = []
      session.on_event = events.append
      session.storage.store_attachment = _fails(failed)
      final = session.run_turn(_user())
      reply = [("user", "hi"), ("assistant", "see"),
               ("assistant", "[image not kept: %s]" % why),
               ("assistant", " and more")]
      assert _texts(session.conv) == reply, _texts(session.conv)
      assert [b.type for b in final.content] == ["text"] * 3, final.content
      assert final.stop_reason == "end_turn", final.stop_reason
      assert _IMAGE in events, "the window was not told of the image"
      turn = session.turn
      assert turn.outcome.kind == KIND_FINISHED, turn.outcome
      assert turn.settle_result == COMMITTED, turn.settle_error
      if not isinstance(log, _FullLog):
        said = log.getvalue().splitlines()
        assert len(said) == 1 and "image" in said[0] and why in said[0], said
      saved = session.storage.load(session.conv.meta.id)
      assert _texts(saved) == reply, _texts(saved)
      session.run_turn(_user("again"))
      assert session.turn.settle_result == COMMITTED
    finally:
      shutil.rmtree(tmp)


def exercise_a_log_that_cannot_be_written_costs_no_turn():
  """What goes wrong beside a turn is said in the session log, and the turn
  goes on. So it does when the log cannot be written: it is on the disk that
  is full as well, or it was closed under a worker that is still running. An
  exception that does end the turn reaches the caller as itself."""
  def autosave(session):
    session.autosave_interval_s = 0
    no_autosave(session)

  def no_autosave(session):
    real = session.storage.save_snapshot

    def save(*args, **kwds):
      if not kwds["reindex"]:
        raise OSError("disk full")
      return real(*args, **kwds)                 # the final commit

    session.storage.save_snapshot = save

  def round_note(session):
    session.tool_round_note = _fails(RuntimeError("no reading"))

  def tool(session):
    _echo_tool(session, "breaks", _fails(ValueError("broke")))

  def silent_tool(session):
    _echo_tool(session, "breaks", _fails(ValueError()))

  def resume_point(session):
    session.agent.resume_point = _fails(RuntimeError("no point"))

  def running_session(session):
    session.agent.resume_point_in_turn = _fails(RuntimeError("no session"))

  def kept_reply(session):
    real = session.conv.append

    def append(message):
      if message.role == "assistant":
        raise RuntimeError("not kept")
      real(message)

    session.conv.append = append

  answers = [[TextDelta(text="see")] + _TOOL_ROUND, _ANSWER]
  breaks = [[ToolUseRequested(id="t1", name="breaks", input={}),
             TurnDone(stop_reason="tool_use", finish="tool_use")], _ANSWER]
  boom = RuntimeError("boom")
  wrong = []
  cases = (
    (autosave, [_ANSWER], "mid-turn autosave failed", None),
    (no_autosave, answers, "iteration checkpoint failed", None),
    (round_note, answers, "tool-round note skipped", None),
    (tool, breaks, "Tool 'breaks' raised: broke", None),
    (silent_tool, breaks, "Tool 'breaks' raised: ValueError", None),
    (resume_point, [_ANSWER], "resume point was not read", None),
    (running_session, answers, "session of the turn was not read", None),
    (kept_reply, [[TextDelta(text="see"), boom]], "was not kept", boom))
  for log, (prepare, scripts, said, error) in [
      (make(), case) for make in (_FullLog, _ClosedLog) for case in cases]:
    kind = type(log).__name__
    session, tmp = _session(scripts, log=log)
    try:
      _echo_tool(session)
      prepare(session)
      raised = None
      try:
        session.run_turn(_user())
      except Exception as e:
        raised = e
      turn = session.turn
      ended = (raised, turn.outcome.kind, turn.settle_result)
      if ended != (error, KIND_CRASHED if error else KIND_FINISHED, COMMITTED):
        wrong.append((kind, said, ended))
      if error is None and _texts(session.conv)[-1:] != [
          ("assistant", "answer")]:
        wrong.append((kind, said, _texts(session.conv)))
      if not any(said in text for text in log.tried):
        wrong.append((kind, said, "was not said", log.tried))
    finally:
      shutil.rmtree(tmp)
  assert wrong == [], "\n".join(repr(w) for w in wrong)


def exercise_a_backends_own_loop_goes_on_without_an_image():
  """A backend that runs its own tools delivers a tool's image ahead of the
  result. The round is completed and committed as it is with an image that
  was kept."""
  session, tmp = _session([
    [ToolUseRequested(id="t1", name="Read", input={}), _IMAGE,
     ToolResultObserved(tool_use_id="t1", content="a plot", name="Read")]
    + _ANSWER])
  try:
    session.storage.store_attachment = _fails(OSError("no space"))
    session.run_turn(_user())
    assert _texts(session.conv) == [
      ("user", "hi"), ("assistant", "tool_use:t1"),
      ("assistant", "[image not kept: no space]"),
      ("user", "tool_result:t1:a plot"), ("assistant", "answer")], (
      _texts(session.conv))
    assert len(session.conv.messages) == 4, len(session.conv.messages)
    assert session.turn.outcome.kind == KIND_FINISHED, session.turn.outcome
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_with_an_image_in_a_project_that_cannot_be_written():
  """The program runs there and saves nothing, images included. The turn has
  its answer, and says why the image is not in it."""
  name = "exercise_a_turn_with_an_image_in_a_project_that_cannot_be_written"
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: %s: needs POSIX permissions and a user other than root"
          % name)
    return
  tmp = tempfile.mkdtemp()
  storage = ConversationStorage(Path(tmp), log=null_out())
  session, other = _session([[_IMAGE] + _ANSWER], storage=storage)
  shutil.rmtree(other)
  os.chmod(tmp, 0o500)
  try:
    _status, session.lease = storage.first_save(session.conv)
    final = session.run_turn(_user())
    texts = [b.data.get("text", b.type) for b in final.content]
    assert len(texts) == 2 and texts[1] == "answer", texts
    assert texts[0].startswith("[image not kept: "), texts
    assert "Permission denied" in texts[0], texts
    turn = session.turn
    assert turn.outcome.kind == KIND_FINISHED, turn.outcome
    assert turn.settle_result == NOT_APPLICABLE, turn.settle_error
  finally:
    os.chmod(tmp, 0o700)
    shutil.rmtree(tmp)


def exercise_the_cancel_argument_is_optional():
  session, tmp = _session([_ANSWER])
  try:
    session.run_turn(_user())
    assert session.turn.state == SETTLED and not session.cancel.is_set()
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_the_driver_made_is_left_for_it_to_settle():
  session, tmp = _session([_ANSWER])
  try:
    token = CancelToken()
    turn = session.new_turn(token)
    assert turn.cancel is token and turn.state == "running"
    session.run_turn(_user(), turn=turn)
    assert session.turn is turn and session.cancel is token
    assert turn.state == CLOSED and turn.settle_result is None
    assert not slot_for(session.agent).ready()
    assert not (session.storage.conv_dir(session.conv.meta.id)
                / "messages.json").exists(), "the session committed it"
    assert turn.settle() == COMMITTED
    slot_for(session.agent).free(turn)
    assert slot_for(session.agent).ready()
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def exercise_a_second_worker_on_the_agent_raises():
  gate = _Gate()
  agent = _Scripted([[TextDelta(text="one"), gate] + _ANSWER, _ANSWER])
  first, tmp = _session(None, agent=agent)
  second, tmp2 = _session(None, agent=agent)
  try:
    worker = threading.Thread(
      target=lambda: first.run_turn(_user(), CancelToken()))
    worker.start()
    assert gate.reached.wait(10)
    try:
      second.run_turn(_user("two"), CancelToken())
    except RuntimeError as e:
      assert "live worker" in str(e), e
    else:
      raise AssertionError("a second worker ran on the agent")
    assert second.conv.messages == [], "the refused turn left a message"
    assert agent.calls == 1
    gate.release.set()
    worker.join(10)
    assert not worker.is_alive()
    # The agent is ready again, and the turn that was refused can run.
    assert slot_for(agent).ready()
    second.run_turn(_user("two"), CancelToken())
    assert second.turn.settle_result == COMMITTED
  finally:
    gate.release.set()
    shutil.rmtree(tmp)
    shutil.rmtree(tmp2)


def _abandoned(scripts, gate, register=None):
  """Run a turn whose worker stops at ``gate``, abandon and settle it there,
  then let the worker go. Returns what was on disk when the turn was settled,
  what is there after the worker came back, and the session."""
  session, tmp = _session(scripts)
  if register is not None:
    register(session)
  events = []
  session.on_event = events.append
  turn = session.new_turn()
  worker = threading.Thread(
    target=lambda: session.run_turn(_user(), turn=turn))
  worker.start()
  try:
    assert gate.reached.wait(10)
    outcome = turn.abandon("timeout")
    assert outcome.kind == KIND_ABANDONED and outcome.error == "timeout"
    assert turn.settle() == COMMITTED
    before = _texts(session.storage.load(session.conv.meta.id))
    live_before = _texts(session.conv)
    delivered = len(events)
  finally:
    gate.release.set()
    worker.join(10)
  assert not worker.is_alive()
  slot_for(session.agent).free(turn)   # the driver's part: its worker is back
  after = _texts(session.storage.load(session.conv.meta.id))
  assert after == before, "the worker changed the disk after its turn closed"
  assert _texts(session.conv) == live_before, \
    "the worker changed the conversation after its turn closed"
  assert len(events) == delivered, "an event was delivered after the close"
  assert turn.outcome.kind == KIND_ABANDONED and turn.state == SETTLED
  saved = session.storage.load(session.conv.meta.id)
  shutil.rmtree(tmp)
  return before, saved, session


def exercise_an_abandoned_turn_saves_its_partial_reply_once():
  gate = _Gate()
  before, saved, session = _abandoned(
    [[TextDelta(text="partial"), gate, TextDelta(text=" and more")] + _ANSWER],
    gate)
  assert before == [("user", "hi"), ("assistant", "partial")], before
  assert saved.messages[-1].stop_reason == "cancelled", "marked as cut off"
  # The reply was never appended to the live conversation: it was held
  # outside it while it streamed, and the frozen snapshot is what was saved.
  assert _texts(session.conv) == [("user", "hi")]
  assert not slot_for(session.agent).ready(), "abandoned: never ready again"
  assert session.turn.drained, "the worker did come back"


def exercise_an_abandoned_turn_answers_its_open_tool_calls():
  gate = _Gate()
  before, saved, _session_ = _abandoned(
    [[TextDelta(text="calling"),
      ToolUseRequested(id="t1", name="echo", input={}), gate,
      TurnDone(stop_reason="tool_use", finish="tool_use")], _ANSWER],
    gate, register=_echo_tool)
  assert before == [
    ("user", "hi"), ("assistant", "calling"), ("assistant", "tool_use:t1"),
    ("user", "tool_result:t1:Cancelled by user.")], before
  assert saved.messages[-1].content[0].data["is_error"] is True


def exercise_a_turn_abandoned_inside_a_tool_call_answers_it():
  gate = _Gate()

  def register(session):
    def handler(name, input, cancel, session, tool_use_id):
      gate()
      return "late result"
    _echo_tool(session, handler=handler)

  before, _saved, _session_ = _abandoned(
    [_TOOL_ROUND, _ANSWER], gate, register=register)
  assert before == [
    ("user", "hi"), ("assistant", "tool_use:t1"),
    ("user", "tool_result:t1:Cancelled by user.")], before


_TWO_TOOLS = [ToolUseRequested(id="t1", name="job", input={}),
              ToolUseRequested(id="t2", name="last", input={}),
              TurnDone(stop_reason="tool_use", finish="tool_use")]


def _two_tools(session, last, job=lambda: "job 17 finished"):
  """Register the tools of ``_TWO_TOOLS``: ``job``, which finishes unless the
  caller says otherwise, and ``last``. Each does what the function given for
  it does."""
  _echo_tool(session, "job", lambda name, input, cancel, session,
             tool_use_id: job())
  _echo_tool(session, "last", lambda name, input, cancel, session,
             tool_use_id: last())


def _tool_results(conv):
  """Each tool result of ``conv``, as (tool call, text, is_error)."""
  return [(b.data["tool_use_id"], b.data["content"][0].data["text"],
           b.data["is_error"])
          for m in conv.messages for b in m.content if b.type == "tool_result"]


def exercise_a_turn_abandoned_in_its_second_tool_keeps_the_first_result():
  """The first call of the batch has finished and the second has not
  returned. What is saved says so: a finished job that reads as cancelled
  would be run again by whoever resumes the conversation."""
  gate = _Gate()

  def last():
    gate()
    return "late result"

  before, saved, session = _abandoned(
    [_TWO_TOOLS, _ANSWER], gate, register=lambda s: _two_tools(s, last))
  assert before[:3] == [
    ("user", "hi"), ("assistant", "tool_use:t1"),
    ("assistant", "tool_use:t2")], before
  assert _tool_results(saved) == [
    ("t1", "job 17 finished", False),
    ("t2", "Cancelled by user.", True)], _tool_results(saved)
  assert len(saved.messages) == 3, "the round is answered by one message"
  # The second one came back after the close, and the record is closed to it.
  answered = [b.data["tool_use_id"] for b in session.turn.reply.answered]
  assert answered == ["t1"], answered


def exercise_a_result_changed_after_the_turn_was_cut_off_is_saved_as_it_was():
  """The worker of a turn that was given up on is still running, with the
  results it has made in its hands. What it does to one of them before the
  commit is made changes nothing of what is saved."""
  gate = _Gate()

  def last():
    gate()
    block = session.turn.reply.answered[0]
    assert block.data["tool_use_id"] == "t1", block
    block.data["content"][0].data["text"] = "changed"
    block.data["is_error"] = True
    changed.append(block)
    return "late result"

  changed = []
  session, tmp = _session([_TWO_TOOLS, _ANSWER])
  _two_tools(session, last)
  turn = session.new_turn()
  worker = threading.Thread(
    target=lambda: session.run_turn(_user(), turn=turn), daemon=True)
  worker.start()
  try:
    assert gate.reached.wait(10)
    turn.abandon("timeout")
    gate.release.set()
    worker.join(10)
    assert not worker.is_alive() and len(changed) == 1, changed
    assert turn.settle() == COMMITTED, turn.settle_error
    saved = _tool_results(session.storage.load(session.conv.meta.id))
    assert saved == [("t1", "job 17 finished", False),
                     ("t2", "Cancelled by user.", True)], saved
  finally:
    gate.release.set()
    worker.join(10)
    shutil.rmtree(tmp)


def exercise_an_abandoned_batch_keeps_every_kind_of_answer_it_has():
  """A call that failed or was denied has its answer as well: the model is to
  read that, and not that the user cancelled it."""
  gate = _Gate()

  def register(session):
    def refuses(*args, **kwds):
      raise Sorry("no such file")

    def breaks(*args, **kwds):
      raise ValueError("broke")

    def stuck(*args, **kwds):
      gate()
      return "late result"

    for name, handler in (("refuses", refuses), ("breaks", breaks),
                          ("odd", lambda *args, **kwds: {("a", "b"): 1}),
                          ("denied", None), ("stuck", stuck), ("next", None)):
      _echo_tool(session, name, handler)
    resolve = session.policy.resolve
    session.policy.resolve = lambda name: (
      "deny" if name == "denied" else resolve(name))

  names = ("refuses", "breaks", "odd", "denied", "stuck", "next")
  _before, saved, _session_ = _abandoned(
    [[ToolUseRequested(id=name, name=name, input={}) for name in names]
     + [TurnDone(stop_reason="tool_use", finish="tool_use")], _ANSWER],
    gate, register=register)
  results = _tool_results(saved)
  assert [r[0] for r in results] == list(names), results
  assert all(is_error for _id, _text, is_error in results), results
  texts = [text for _id, text, _is_error in results]
  assert texts[2].startswith("Tool error: keys must be"), texts
  assert texts[:2] + texts[3:] == [
    "no such file", "Tool error: broke", "Denied by user policy",
    "Cancelled by user.", "Cancelled by user."], texts


def exercise_a_crash_in_the_dispatch_keeps_the_results_it_has():
  """An exception leaves the dispatch: out of the second tool, or out of the
  delivery of the finished batch. Only a call with no result is answered with
  the error, on disk and in the conversation the session goes on with: with
  its text, or with its name if it has none."""
  def leaves():
    raise SystemExit("the tool left")

  def leaves_without_a_word():
    raise SystemExit()

  def refuses(event):
    if isinstance(event, ToolResultsBatched):
      raise RuntimeError("the sink failed")

  for last, on_event, error, expected in (
      (leaves, lambda event: None, SystemExit,
       ("t2", "The turn ended on an error: the tool left", True)),
      (leaves_without_a_word, lambda event: None, SystemExit,
       ("t2", "The turn ended on an error: SystemExit", True)),
      (lambda: "done too", refuses, RuntimeError,
       ("t2", "done too", False))):
    session, tmp = _session([_TWO_TOOLS, _ANSWER])
    try:
      _two_tools(session, last)
      session.on_event = on_event
      try:
        session.run_turn(_user())
      except error:
        pass
      else:
        raise AssertionError("the error did not reach the caller")
      assert session.turn.outcome.kind == KIND_CRASHED, session.turn.outcome
      results = [("t1", "job 17 finished", False), expected]
      assert _tool_results(session.conv) == results, _tool_results(session.conv)
      saved = session.storage.load(session.conv.meta.id)
      assert _tool_results(saved) == results, _tool_results(saved)
      assert len(saved.messages) == 3, _texts(saved)
      session.on_event = lambda event: None
      session.run_turn(_user("again"))
      assert session.turn.outcome.kind == KIND_FINISHED
    finally:
      shutil.rmtree(tmp)


def exercise_a_stopped_batch_that_is_cut_off_keeps_each_cancelled_answer():
  """A Stop reaches the first of two calls: while its approval is decided,
  while its card is up, or while it runs. Both calls have their answer by the
  time the turn is cut off, before the round is in the conversation. Each is
  saved once, with what became of that call, and not with the text for a call
  that has none."""
  def never():
    raise AssertionError("a tool ran after the cancel")

  def as_it_is_decided(session):
    _two_tools(session, never, job=never)
    resolve = session.policy.resolve

    def stopped(name):
      session.turn.request_cancel("stop")
      return resolve(name)

    session.policy.resolve = stopped

  def at_its_card(session):
    _two_tools(session, never, job=never)
    session.policy = ToolPolicy(default="ask")
    real = session.approvals.open

    def stopped(*args, **kwds):
      future = real(*args, **kwds)
      session.turn.request_cancel("stop")
      return future

    session.approvals.open = stopped

  def as_it_runs(session):
    def stopped():
      session.turn.request_cancel("stop")
      raise TurnCancelled()

    _two_tools(session, never, job=stopped)

  def refuses(event):
    if isinstance(event, ToolResultsBatched):
      raise RuntimeError("the sink failed")

  for stop, first in ((as_it_is_decided, "Cancelled before dispatch"),
                      (at_its_card, "Cancelled by user"),
                      (as_it_runs, "Cancelled during execution")):
    results = [("t1", first, True), ("t2", "Cancelled before dispatch", True)]
    gate = _Gate()

    def register(session):
      stop(session)
      # Asked for once both calls are answered, before the message goes in.
      session.tool_round_note = lambda agent, messages: gate()

    _before, saved, _session_ = _abandoned([_TWO_TOOLS], gate, register)
    assert _tool_results(saved) == results, (
      stop.__name__, "abandoned", _tool_results(saved))
    # The same, with the turn ended by an exception at the end of the batch.
    session, tmp = _session([_TWO_TOOLS])
    try:
      stop(session)
      session.on_event = refuses
      try:
        session.run_turn(_user())
      except RuntimeError as e:
        assert "the sink failed" in str(e), e
      else:
        raise AssertionError("the error did not reach the caller")
      saved = session.storage.load(session.conv.meta.id)
      for conv in (session.conv, saved):
        assert _tool_results(conv) == results, (
          stop.__name__, "crashed", _tool_results(conv))
    finally:
      shutil.rmtree(tmp)


def exercise_an_autosave_under_way_is_all_there_is_when_the_snapshot_fails():
  """The autosave has passed its check when the turn is abandoned. A close
  with a snapshot to commit has it refused, and commits. A close whose
  snapshot failed has nothing newer, so it lets the autosave through."""
  real = session_module._resumable_snapshot
  for fails in (False, True):
    session, tmp = _session([[TextDelta(text="typed")] + _ANSWER[1:]])
    session.autosave_interval_s = 0
    gate, status = _Gate(), []
    save = session.storage.save_snapshot

    def held(*args, **kwds):
      if threading.current_thread() is not worker:
        return save(*args, **kwds)
      gate()                             # numbered, and past the turn's check
      status.append(save(*args, **kwds))
      return status[-1]

    def snapshot(conv, record, cut_off):
      if cut_off and fails:
        raise RuntimeError("no snapshot")
      return real(conv, record, cut_off)

    session.storage.save_snapshot = held
    session_module._resumable_snapshot = snapshot
    try:
      turn = session.new_turn()
      worker = threading.Thread(
        target=lambda: session.run_turn(_user(), turn=turn), daemon=True)
      worker.start()
      assert gate.reached.wait(10)
      turn.abandon("close")
      result = turn.settle()
      gate.release.set()
      worker.join(10)
      assert not worker.is_alive()
      assert result == (FAILED if fails else COMMITTED), turn.settle_error
      assert [s == storage_module.SAVE_WRITTEN for s in status] == [fails], (
        fails, status)
      saved = session.storage.load(session.conv.meta.id)
      assert _texts(saved) == [("user", "hi"), ("assistant", "typed")], (
        fails, _texts(saved))
      assert saved.messages[-1].stop_reason == (
        None if fails else "cancelled"), (fails, saved.messages[-1])
    finally:
      gate.release.set()
      session_module._resumable_snapshot = real
      shutil.rmtree(tmp)


def exercise_a_batch_that_is_complete_is_delivered_and_answered_once():
  """One event with every block, in the order of the calls, and one message
  with the same blocks -- also when a cancel ends the second call."""
  def cancelled():
    raise TurnCancelled()

  for last, expected in (
      (lambda: "done too", ("t2", "done too", False)),
      (cancelled, ("t2", "Cancelled during execution", True))):
    session, tmp = _session([_TWO_TOOLS, _ANSWER])
    try:
      _two_tools(session, last)
      events = []
      session.on_event = events.append
      session.run_turn(_user())
      results = [("t1", "job 17 finished", False), expected]
      assert _tool_results(session.conv) == results, _tool_results(session.conv)
      batches = [e for e in events if isinstance(e, ToolResultsBatched)]
      assert len(batches) == 1, batches
      assert batches[0].blocks == session.conv.messages[2].content, batches
      saved = session.storage.load(session.conv.meta.id)
      assert _tool_results(saved) == results, _tool_results(saved)
    finally:
      shutil.rmtree(tmp)


def exercise_a_turn_abandoned_after_its_tool_results_answers_nothing_twice():
  """The tool calls are answered in the conversation and leave the turn's
  record in one step. A turn cut off just afterward -- here inside the
  checkpoint that follows the results -- has nothing left to answer."""
  gate = _Gate()

  def register(session):
    _echo_tool(session)
    real = session.storage.save_snapshot

    def held(conv, reindex=True, snapshot=None, lease=None):
      if threading.current_thread() is not threading.main_thread() \
         and not gate.reached.is_set():
        gate()                           # the worker's first save: the checkpoint
      return real(conv, reindex=reindex, snapshot=snapshot, lease=lease)

    session.storage.save_snapshot = held

  before, _saved, _session_ = _abandoned(
    [_TOOL_ROUND, _ANSWER], gate, register=register)
  assert before == [
    ("user", "hi"), ("assistant", "tool_use:t1"),
    ("user", "tool_result:t1:ok")], before


def exercise_a_turn_abandoned_after_its_calls_were_answered_adds_no_second():
  """The calls of a response that ran no tool are answered in the conversation
  and leave the turn's record in one step, wherever the turn ended: on an
  error, on a cancel before the dispatch, at the cap. A turn cut off just
  afterward has nothing left to answer."""
  def cancel(session):
    session.turn.request_cancel("stop")

  error = AgentError(message="API 529", recoverable=True)
  open_call = _TOOL_ROUND[:1]
  for script, max_turns, last in (
      (open_call + [error], None, "API 529"),
      (_TOOL_ROUND + [cancel], None, "Cancelled by user."),
      (_TOOL_ROUND, 1, "[Subagent stopped at turn cap (1)]")):
    session, tmp = _session([])
    gate = _Gate()
    try:
      _echo_tool(session)
      session.agent.scripts = [[
        (lambda item=item: item(session)) if item is cancel else item
        for item in script]]
      real = session._answer_pending_tool_uses

      def answered(*args, **kwds):
        real(*args, **kwds)
        gate()                           # the calls have just been answered

      session._answer_pending_tool_uses = answered
      turn = session.new_turn()
      worker = threading.Thread(target=lambda: session.run_turn(
        _user(), turn=turn, max_turns=max_turns), daemon=True)
      worker.start()
      assert gate.reached.wait(10)
      turn.abandon("close")
      assert turn.settle() == COMMITTED, turn.settle_error
      saved = session.storage.load(session.conv.meta.id)
      assert _tool_results(saved) == [("t1", last, True)], _tool_results(saved)
      assert len(saved.messages) == 3, _texts(saved)
      gate.release.set()
      worker.join(10)
      assert not worker.is_alive()
    finally:
      gate.release.set()
      shutil.rmtree(tmp)


def exercise_a_closed_turn_leaves_the_conversations_metadata_alone():
  """The model and backend are recorded for the turn that runs. One that was
  closed before its worker got there changes neither."""
  session, tmp = _session([_ANSWER, _ANSWER])
  try:
    meta = session.conv.meta
    meta.model, meta.backend = "earlier", "elsewhere"
    session.profile.backend = "fake"
    turn = session.new_turn()
    turn.abandon("close")
    session.run_turn(_user(), turn=turn)
    slot_for(session.agent).free(turn)
    assert (meta.model, meta.backend) == ("earlier", "elsewhere"), meta
    # A turn that runs does record them. The agent of the closed one is never
    # ready again, so this needs another.
    session.agent = _Scripted([_ANSWER])
    session.run_turn(_user())
    assert (meta.model, meta.backend) == ("fake", "fake"), meta
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_closed_before_its_worker_starts_changes_nothing():
  session, tmp = _session([_ANSWER])
  try:
    events = []
    session.on_event = events.append
    turn = session.new_turn()
    turn.abandon("close")
    session.run_turn(_user(), turn=turn)
    slot_for(session.agent).free(turn)
    assert session.conv.messages == [], "the user message was appended"
    assert events == []
    assert session.agent.calls == 0, "the model was asked on a closed turn"
    assert turn.outcome.kind == KIND_ABANDONED
  finally:
    shutil.rmtree(tmp)


class _Asked(_Scripted):
  """Counts the calls of ``stream_turn`` itself, iterated or not."""

  def __init__(self, scripts):
    super().__init__(scripts)
    self.asked = 0

  def stream_turn(self, conversation, tools, cancel):
    self.asked += 1
    return super().stream_turn(conversation, tools, cancel)


_IMAGE = ImageEmitted(id="i1", mime="image/png", data=b"the bytes")


def _written(session):
  """The names of the calls that write to the session's storage, as they are
  made from now on."""
  calls = []

  def spy(name):
    real = getattr(session.storage, name)

    def spied(*args, **kwds):
      calls.append(name)
      return real(*args, **kwds)

    setattr(session.storage, name, spied)

  for name in ("store_attachment", "save_snapshot", "save"):
    spy(name)
  return calls


def exercise_a_turn_closed_before_the_call_is_not_run():
  """However it was closed, and whatever the session's depth: the agent is
  not asked, nothing is published, the outcome stays, and the caller gets an
  empty message that says cancelled."""
  def by_its_parent(session):
    turn = session.bind_turn(Turn("c_parent", parent=Turn("c_parent")))
    turn.parent.close(TurnOutcome(kind=KIND_FINISHED, finish=CLEAN))
    return turn

  def before_it_was_bound(session):
    parent = Turn("c_parent")
    parent.close(TurnOutcome(kind=KIND_FINISHED, finish=CLEAN))
    return session.bind_turn(Turn("c_parent", parent=parent))

  def by_its_driver(session):
    turn = session.new_turn()
    turn.abandon("close")
    return turn

  def by_a_failure(session):
    turn = session.new_turn()
    turn.close(TurnOutcome(kind=KIND_CRASHED, error="no build"))
    return turn

  def and_settled(session):
    turn = by_a_failure(session)
    turn.settle()
    return turn

  for depth in (0, 1):
    for closed in (by_its_parent, before_it_was_bound, by_its_driver,
                   by_a_failure, and_settled):
      where = (depth, closed.__name__)
      agent = _Asked([[TextDelta(text="late"), _IMAGE] + _ANSWER])
      session, tmp = _session(None, agent=agent, depth=depth)
      try:
        session.autosave_interval_s = 0
        events = []
        session.on_event = events.append
        turn = closed(session)
        outcome, before = turn.outcome, dataclasses.asdict(turn.outcome)
        state = turn.state
        writes = _written(session)
        final = session.run_turn(_user(), turn=turn)
        assert agent.asked == 0, (where, "the model was asked")
        assert session.conv.messages == [], where
        assert events == [] and writes == [], (where, events, writes)
        assert turn.outcome is outcome, where
        assert dataclasses.asdict(outcome) == before, (where, outcome)
        assert turn.state == state, (where, turn.state)
        assert (final.role, final.content, final.stop_reason) == (
          "assistant", [], "cancelled"), (where, final)
      finally:
        shutil.rmtree(tmp)


def exercise_a_session_runs_a_turn_made_elsewhere():
  """A child's turn is made where its launch is accepted, before there is a
  session to run it. The session that gets it binds it as it binds its own."""
  session, tmp = _session([_ANSWER, _ANSWER], depth=1)
  try:
    heard, given = [], []
    session.on_event = heard.append
    session.lease = object()
    parent = Turn("c_parent")
    turn = Turn("c_parent", parent=parent)
    assert session.bind_turn(turn) is turn
    record = turn.reply
    assert record is not None
    assert turn.lease is session.lease, "the lease was not bound"
    assert session.bind_turn(turn).reply is not record, \
      "a reply record is used again"
    session.run_turn(_user(), turn=turn)
    assert session.turn is turn and session.cancel is turn.cancel
    assert _texts(session.conv) == [("user", "hi"), ("assistant", "answer")]
    assert [type(e).__name__ for e in heard] == ["TextDelta", "TurnDone"]
    assert turn.state == CLOSED and turn.outcome.kind == KIND_FINISHED
    assert turn.conv_id == "c_parent" and turn.parent is parent
    # The maker of the turn settles it. The child's transcript is its
    # parent's to keep, so there is nothing to commit.
    result = turn.settle()
    assert result == NOT_APPLICABLE, result
    slot_for(session.agent).free(turn)
    assert not (Path(tmp) / ".phenix_agent").exists()
    assert parent.state == RUNNING and parent.drained
    # With a sink of its own the turn's events go there instead.
    second = session.bind_turn(Turn("c_parent", parent=parent), given.append)
    session.run_turn(_user("again"), turn=second)
    assert [type(e).__name__ for e in given] == ["TextDelta", "TurnDone"], \
      "the sink that was given heard %s" % given
    assert len(heard) == 2, heard
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_gets_its_reply_record_with_the_rest_of_its_binding():
  """Under the turn's lock. A child is bound when its parent can already close
  it, and that close finds the record and the conversation, or neither."""
  session, tmp = _session([_ANSWER], depth=1)
  gate = _Gate()
  try:
    turn = Turn("c_parent", parent=Turn("c_parent"))
    holder = threading.Thread(target=lambda: turn.publish(gate), daemon=True)
    holder.start()
    assert gate.reached.wait(10)
    binder = threading.Thread(target=lambda: session.bind_turn(turn),
                              daemon=True)
    binder.start()
    binder.join(0.1)
    assert binder.is_alive(), "bound while another thread held the turn"
    assert turn.reply is None, "the record was set without the turn's lock"
    gate.release.set()
    binder.join(10)
    holder.join(10)
    assert turn.reply is not None and turn._conv is session.conv
  finally:
    gate.release.set()
    shutil.rmtree(tmp)


def exercise_a_top_level_turn_made_elsewhere_is_committed():
  session, tmp = _session([_ANSWER])
  try:
    turn = session.bind_turn(Turn(session.conv.meta.id))
    session.run_turn(_user(), turn=turn)
    result = turn.settle()
    assert result == COMMITTED, result
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def _cut_off(make, end):
  """Run a child session's turn from ``make``, call ``end`` on it while the
  stream is paused in the middle of a reply, then let the worker go. Returns
  what ``run_turn`` gave the worker."""
  gate = _Gate()
  agent = _Asked([
    [TextDelta(text="partial"), _IMAGE, gate, TextDelta(text=" and more"),
     _IMAGE] + _TOOL_ROUND, _ANSWER])
  session, tmp = _session(None, agent=agent, depth=1)
  dispatched, events, got = [], [], []
  _echo_tool(session, handler=lambda *args, **kwds: dispatched.append(1))
  session.on_event = events.append
  writes = _written(session)
  turn = session.bind_turn(make())

  def work():
    try:
      got.append(session.run_turn(_user(), turn=turn))
    except BaseException as e:
      got.append(e)

  worker = threading.Thread(target=work, daemon=True)
  worker.start()
  try:
    assert gate.reached.wait(10)
    assert writes == ["store_attachment"], writes
    end(turn)
    assert turn.state == CLOSED and turn.cancel.is_set(), turn.state
    outcome, live = turn.outcome, _texts(session.conv)
    delivered = len(events)
    assert outcome.kind == KIND_ABANDONED, outcome
    assert turn.settle() == NOT_APPLICABLE
    assert not turn.drained, "its worker is still in the stream"
  finally:
    gate.release.set()
    worker.join(10)
  assert not worker.is_alive()
  slot_for(agent).free(turn)
  assert turn.drained
  assert _texts(session.conv) == live == [("user", "hi")], _texts(session.conv)
  assert writes == ["store_attachment"], "an image was stored after the close"
  assert len(events) == delivered, "an event was delivered after the close"
  assert agent.asked == 1 and dispatched == [], (agent.asked, dispatched)
  assert turn.outcome is outcome
  shutil.rmtree(tmp)
  return got[0]


def exercise_a_child_closed_by_its_parent_publishes_nothing_more():
  """The parent ends normally while the child's stream is paused. What the
  child's worker does afterward goes nowhere, and ``run_turn`` gives it what
  it gives the worker of a turn its driver abandoned."""
  parent = Turn("c_parent")

  def close_parent(turn):
    parent.close(TurnOutcome(kind=KIND_FINISHED, finish=CLEAN))
    assert turn.state == CLOSED, "the child outlived its parent"
    assert turn.outcome.error == "parent", turn.outcome
    assert not parent.drained, "a child of it is still working"

  by_parent = _cut_off(lambda: Turn("c_parent", parent=parent), close_parent)
  assert parent.outcome.kind == KIND_FINISHED and parent.drained
  by_driver = _cut_off(lambda: Turn("c_parent"),
                       lambda turn: turn.abandon("timeout"))
  for final in (by_parent, by_driver):
    assert isinstance(final, Message), repr(final)
    assert [b.type for b in final.content] == ["text", "image"], final
    assert final.content[0].data["text"] == "partial"
    # Not "cancelled": who ran the turn reads how it ended from the outcome.
    assert final.stop_reason is None, final.stop_reason


def exercise_one_function_says_what_a_turn_done_is():
  for finish, stop_reason, expected in (
      ("cap", "tool_use", TERMINAL),      # the canonical finish decides
      ("tool_use", "end_turn", BOUNDARY),
      ("clean", "end_turn", TERMINAL),
      ("cancelled", "tool_use", TERMINAL),
      ("", "tool_use", BOUNDARY),         # an older event: the raw reason
      ("", "end_turn", TERMINAL),
      ("", "", TERMINAL)):
    got = classify_turn_done(TurnDone(stop_reason=stop_reason, finish=finish))
    assert got == expected, (finish, stop_reason, got)


def exercise_the_outcome_of_a_tool_round_and_an_answer():
  session, tmp = _session([_TOOL_ROUND, _ANSWER])
  try:
    _echo_tool(session)
    session.run_turn(_user(), CancelToken())
    out = session.turn.outcome
    assert (out.kind, out.finish, out.rounds) == (KIND_FINISHED, CLEAN, 2), out
    assert out.error == "" and out.late_error == ""
  finally:
    shutil.rmtree(tmp)


def exercise_the_outcome_of_a_provider_error():
  session, tmp = _session([_TOOL_ROUND, [
    AgentError(message="API 529: overloaded", recoverable=True)]])
  try:
    _echo_tool(session)
    session.run_turn(_user(), CancelToken())
    out = session.turn.outcome
    assert out.kind == KIND_PROVIDER_ERROR, out
    assert out.error == "API 529: overloaded" and out.rounds == 2
    assert session.turn.settle_result == COMMITTED
  finally:
    shutil.rmtree(tmp)


def exercise_the_outcome_of_a_response_with_no_terminal_event():
  session, tmp = _session([_TOOL_ROUND, []])
  try:
    _echo_tool(session)
    session.run_turn(_user(), CancelToken())
    out = session.turn.outcome
    assert out.kind == KIND_NO_TERMINAL_EVENT and out.rounds == 2, out
  finally:
    shutil.rmtree(tmp)


def exercise_an_error_after_a_clean_answer_is_a_late_error():
  session, tmp = _session([_ANSWER + [
    AgentError(message="stream reset", recoverable=True)]])
  try:
    session.run_turn(_user(), CancelToken())
    out = session.turn.outcome
    assert out.kind == KIND_FINISHED and out.finish == CLEAN, out
    assert out.late_error == "stream reset" and out.error == ""
  finally:
    shutil.rmtree(tmp)


def exercise_the_first_terminal_and_the_last_error_state_the_outcome():
  """Of two terminals in one response the first ended it. Of two errors with
  no terminal the last did, and of two errors after a terminal the first is
  the late one. Every event is still delivered."""
  def errors(*messages):
    return [AgentError(message=m, recoverable=True) for m in messages]

  capped = TurnDone(stop_reason="max_tokens", finish="truncated")
  clean = TurnDone(stop_reason="end_turn", finish=CLEAN)
  for script, expected in (
      ([capped, clean], (KIND_FINISHED, "truncated", "", "")),
      ([clean, capped], (KIND_FINISHED, CLEAN, "", "")),
      (errors("one", "two"), (KIND_PROVIDER_ERROR, "", "two", "")),
      ([clean] + errors("one", "two"), (KIND_FINISHED, CLEAN, "", "one"))):
    session, tmp = _session([[TextDelta(text="answer")] + script])
    try:
      events = []
      session.on_event = events.append
      session.run_turn(_user())
      out = session.turn.outcome
      assert (out.kind, out.finish, out.error, out.late_error) == expected, (
        out, expected)
      assert events[1:] == script, events
    finally:
      shutil.rmtree(tmp)


def exercise_a_stream_that_raises_is_a_crash_and_the_answer_is_saved():
  session, tmp = _session([[TextDelta(text="answer"), RuntimeError("boom")]])
  try:
    try:
      session.run_turn(_user(), CancelToken())
    except RuntimeError as e:
      assert "boom" in str(e)
    else:
      raise AssertionError("the exception did not reach the caller")
    turn = session.turn
    assert turn.outcome.kind == KIND_CRASHED and "boom" in turn.outcome.error
    assert turn.state == SETTLED and turn.settle_result == COMMITTED
    assert slot_for(session.agent).ready()
    saved = session.storage.load(session.conv.meta.id)
    assert _texts(saved) == [("user", "hi"), ("assistant", "answer")], \
      _texts(saved)
    # The session goes on after a crash, so what was saved is also what the
    # live conversation holds.
    assert _texts(session.conv) == _texts(saved)
  finally:
    shutil.rmtree(tmp)


def exercise_a_cancel_that_unwinds_the_stream_drops_the_aborted_response():
  """A backend that raises ``TurnCancelled`` mid-response: the turn is
  cancelled, not crashed, and what is saved is what the conversation holds --
  the committed iterations, without the response that was cut short."""
  session, tmp = _session([_TOOL_ROUND, [TextDelta(text="half a thou"),
                                         TurnCancelled()]])
  try:
    _echo_tool(session)
    try:
      session.run_turn(_user(), CancelToken())
    except TurnCancelled:
      pass
    else:
      raise AssertionError("the cancel did not reach the caller")
    assert session.turn.outcome.kind == KIND_CANCELLED
    assert session.turn.settle_result == COMMITTED
    saved = session.storage.load(session.conv.meta.id)
    assert _texts(saved) == _texts(session.conv) == [
      ("user", "hi"), ("assistant", "tool_use:t1"),
      ("user", "tool_result:t1:ok")], _texts(saved)
  finally:
    shutil.rmtree(tmp)


def exercise_a_tool_that_raises_is_not_a_crash():
  """The model is told what was raised: its text, or its name if it has
  none."""
  for exc, told in (
      (ValueError("tool broke"), "Tool error: tool broke"),
      (ValueError(), "Tool error: ValueError"),
      (Sorry("no such file"), "no such file"),
      (Sorry(), "Sorry")):
    session, tmp = _session([_TOOL_ROUND, _ANSWER])
    try:
      _echo_tool(session, handler=_fails(exc))
      session.run_turn(_user(), CancelToken())
      out = session.turn.outcome
      assert out.kind == KIND_FINISHED and out.finish == CLEAN, out
      results = _tool_results(session.conv)
      assert results == [("t1", told, True)], (repr(exc), results)
    finally:
      shutil.rmtree(tmp)


def exercise_a_result_that_cannot_be_serialized_is_that_calls_error():
  """The tool returned what JSON has no form for. The model is told, as for a
  tool that raised; the other calls of the batch and the turn go on."""
  loop = {}
  loop["itself"] = loop
  for result, reason in (({("a", "b"): 1}, "keys must be"),
                         (loop, "Circular reference")):
    log = io.StringIO()
    session, tmp = _session(
      [[ToolUseRequested(id="t1", name="last", input={}),
        ToolUseRequested(id="t2", name="job", input={}),
        TurnDone(stop_reason="tool_use", finish="tool_use")], _ANSWER], log=log)
    try:
      _two_tools(session, lambda: result)
      final = session.run_turn(_user())
      assert final.stop_reason == "end_turn", final
      out = session.turn.outcome
      assert (out.kind, out.finish, out.rounds) == (
        KIND_FINISHED, CLEAN, 2), out
      first, second = _tool_results(session.conv)
      assert first[0] == "t1" and first[2] is True, first
      assert first[1].startswith("Tool error: ") and reason in first[1], first
      assert second == ("t2", "job 17 finished", False), second
      assert "Tool 'last' raised" in log.getvalue(), log.getvalue()
    finally:
      shutil.rmtree(tmp)


def exercise_the_outcome_of_each_cancel_short_circuit():
  # Before dispatch: the cancel arrives with the tool round's last event. The
  # batch is not begun: no tool runs, no result is delivered, no note is asked
  # for, and the call is answered as cancelled by the user.
  session, tmp = _session([_TOOL_ROUND])
  try:
    ran, events = [], []
    _echo_tool(session, handler=lambda *args, **kwds: ran.append("tool"))
    session.tool_round_note = lambda agent, messages: ran.append("note")
    session.on_event = events.append
    turn = session.new_turn()
    session.agent.scripts[0] = _TOOL_ROUND + [
      lambda: turn.request_cancel("stop")]
    session.run_turn(_user(), turn=turn)
    assert turn.outcome.kind == KIND_CANCELLED, turn.outcome
    assert turn.outcome.driver_cancel == "stop" and turn.outcome.rounds == 1
    assert ran == [], ran
    assert [type(e).__name__ for e in events] == [
      "ToolUseRequested", "TurnDone", "TurnDone"], events
    assert _tool_results(session.conv) == [
      ("t1", "Cancelled by user.", True)], _tool_results(session.conv)
  finally:
    shutil.rmtree(tmp)
  # After dispatch: the tool call itself is where the cancel lands.
  session, tmp = _session([_TOOL_ROUND])
  try:
    turn = session.new_turn()

    def handler(name, input, cancel, session, tool_use_id):
      turn.request_cancel("stop")
      return "ok"

    _echo_tool(session, handler=handler)
    session.run_turn(_user(), turn=turn)
    assert turn.outcome.kind == KIND_CANCELLED, turn.outcome
  finally:
    shutil.rmtree(tmp)
  # A caller that only sets the token it passed, as before, is a cancel too.
  session, tmp = _session([_TOOL_ROUND])
  try:
    token = CancelToken()

    def handler(name, input, cancel, session, tool_use_id):
      token.set()
      return "ok"

    _echo_tool(session, handler=handler)
    session.run_turn(_user(), token)
    assert session.turn.outcome.kind == KIND_CANCELLED
  finally:
    shutil.rmtree(tmp)


def exercise_the_outcome_of_the_sessions_cap():
  session, tmp = _session([_TOOL_ROUND])
  try:
    _echo_tool(session)
    session.run_turn(_user(), CancelToken(), max_turns=1)
    out = session.turn.outcome
    assert out.kind == KIND_TURN_CAP and out.rounds == 1, out
  finally:
    shutil.rmtree(tmp)


def exercise_a_childs_turn_has_nothing_to_commit():
  session, tmp = _session([_ANSWER], depth=1)
  try:
    session.run_turn(_user(), CancelToken())
    assert session.turn.state == SETTLED
    assert session.turn.settle_result == NOT_APPLICABLE
    assert not (Path(tmp) / ".phenix_agent").exists()
  finally:
    shutil.rmtree(tmp)


def exercise_a_session_without_storage_has_nothing_to_commit():
  session, tmp = _session([_ANSWER])
  try:
    session.storage = None
    session.run_turn(_user(), CancelToken())
    assert session.turn.settle_result == NOT_APPLICABLE
  finally:
    shutil.rmtree(tmp)


def exercise_the_turn_presents_the_sessions_lease():
  tmp = tempfile.mkdtemp()
  try:
    storage = ConversationStorage(Path(tmp), log=null_out())
    log = io.StringIO()
    session, tmp2 = _session([_ANSWER, _ANSWER], storage=storage, log=log)
    shutil.rmtree(tmp2)
    # No lease: the commit is refused, the failure is said, the caller still
    # gets its message, and the agent is ready for the next turn.
    final = session.run_turn(_user(), CancelToken())
    assert final.stop_reason == "end_turn"
    assert session.turn.settle_result == FAILED
    assert session.turn.settle_error
    assert "save" in log.getvalue().lower(), log.getvalue()
    assert slot_for(session.agent).ready()
    # With the lease the next turn's commit persists both turns.
    status, lease = storage.acquire_lease(session.conv.meta.id)
    session.lease = lease
    session.run_turn(_user("again"), CancelToken())
    assert session.turn.lease is lease
    assert session.turn.settle_result == COMMITTED
    assert _texts(storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer"),
      ("user", "again"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def exercise_a_failed_commit_does_not_stop_the_next_turn():
  session, tmp = _session([_ANSWER, _ANSWER])
  try:
    real = storage_module._atomic_replace

    def failing(tmp_path, path):
      raise OSError("no space left")

    storage_module._atomic_replace = failing
    try:
      session.run_turn(_user(), CancelToken())
    finally:
      storage_module._atomic_replace = real
    assert session.turn.settle_result == FAILED
    assert "no space left" in session.turn.settle_error
    session.run_turn(_user("again"), CancelToken())
    assert session.turn.settle_result == COMMITTED
    assert len(session.storage.load(session.conv.meta.id).messages) == 4
  finally:
    shutil.rmtree(tmp)


class _Resumable(_Scripted):
  """A backend that keeps a session, and says at the end of a turn which one to
  resume. While a turn runs it cannot say."""
  point = ("sid-1",)

  def resume_point(self):
    return self.point


class _InSession(_Resumable):
  """One that can say in mid-turn, too, which session the turn runs in. What it
  says is ``in_turn``, or what that returns. ``asked`` counts the questions."""
  in_turn = ("running",)
  asked = 0

  def resume_point_in_turn(self):
    self.asked += 1
    return self.in_turn() if callable(self.in_turn) else self.in_turn


def exercise_the_session_asks_the_agent_for_its_resume_point():
  session, tmp = _session(None, agent=_Resumable([_ANSWER, _ANSWER]))
  try:
    session.run_turn(_user(), CancelToken())
    assert session.turn.resume_point == ("sid-1",)
    assert session.storage.load(
      session.conv.meta.id).meta.agent_session_id == "sid-1"
    # A resume point that cannot be read costs the turn nothing.
    def broken():
      raise RuntimeError("no point")
    session.agent.resume_point = broken
    session.run_turn(_user("again"), CancelToken())
    assert session.turn.settle_result == COMMITTED
    assert session.conv.meta.agent_session_id == "sid-1"
  finally:
    shutil.rmtree(tmp)


def _ids_saved(session):
  """The resume id on disk, the same in both files, after each save of the turn,
  with whether that was an autosave."""
  saved, real = [], session.storage.save_snapshot

  def recording(conv, **kw):
    status = real(conv, **kw)
    conv_dir = session.storage.conv_dir(session.conv.meta.id)
    doc, meta = [json.loads((conv_dir / name).read_text(encoding="utf-8"))
                 for name in ("messages.json", "meta.json")]
    assert doc["meta"]["agent_session_id"] == meta["agent_session_id"]
    saved.append((not kw["reindex"], meta["agent_session_id"]))
    return status

  session.storage.save_snapshot = recording
  return saved


def exercise_an_autosave_names_the_session_the_turn_runs_in():
  """The program can be killed in mid-turn, and the conversation is resumed then
  by the id that the last autosave wrote. So before each of the two, the one
  every few seconds and the one after a tool round, the agent is asked which
  session the turn runs in, and that is recorded: in the first turn of a
  conversation, which has no id yet, as in a later one. ``(None,)`` takes the id
  away, and ``None`` leaves what is there. So does an answer that is none, a
  failure to answer, and an agent that has no such call. The agent is asked for
  a save, and not for each piece of the reply. What the turn's commit records is
  what the agent says at the end, whatever it said before."""
  piece = [TextDelta(text="half an "), Thinking(text="hm", signature="")]
  tool_round = [ToolUseRequested(id="t1", name="Read", input={}),
                ToolResultObserved(tool_use_id="t1", content="ok")]
  silent = (_Resumable, None)
  for what, script, interval in (
      ("a piece of the reply", piece, 0), ("a tool round", tool_round, 3600)):
    for before in (None, "of old"):
      for (kind, in_turn), during in (
          ((_InSession, ("running",)), "running"),
          ((_InSession, (None,)), None),
          ((_InSession, None), before),
          ((_InSession, "running"), before),
          ((_InSession, _fails(RuntimeError("no answer"))), before),
          (silent, before)):
        for point, after in ((("sid-1",), "sid-1"), ((None,), None),
                             (None, during)):
          case = (what, before, kind.__name__, in_turn, point)
          session, tmp = _session(None, agent=kind([script + _ANSWER]))
          try:
            session.autosave_interval_s = interval
            session.agent.point, session.agent.in_turn = point, in_turn
            session.conv.meta.agent_session_id = before
            saved = _ids_saved(session)
            session.run_turn(_user())
            autosaved = [sid for auto, sid in saved if auto]
            assert len(autosaved) == (1 if interval else 3), (case, saved)
            assert autosaved == [during] * len(autosaved), (case, saved)
            assert saved[-1] == (False, after), (case, saved)
            assert session.conv.meta.agent_session_id == after, case
            if kind is _InSession:
              assert session.agent.asked == len(autosaved), (
                case, session.agent.asked)
          finally:
            shutil.rmtree(tmp)


def exercise_a_turn_that_is_over_records_no_session_it_ran_in():
  """The driver gives the turn up just as the agent is asked, for an autosave,
  which session it runs in. That turn's commit takes the id off, and the answer
  comes too late to put one there."""
  def in_turn():
    session.turn.abandon("close")
    assert session.turn.settle() == COMMITTED, session.turn.settle_error
    return ("too late",)

  session, tmp = _session(None, agent=_InSession(
    [[TextDelta(text="half an ")] + _ANSWER]))
  try:
    session.autosave_interval_s = 0
    session.agent.in_turn = in_turn
    session.conv.meta.agent_session_id = "of old"
    session.run_turn(_user())
    assert session.agent.asked, "it was not asked: this shows nothing"
    assert session.turn.outcome.kind == KIND_ABANDONED
    assert _on_record(session)[:2] == (None, None), _on_record(session)
    assert session.conv.meta.agent_session_id is None
  finally:
    shutil.rmtree(tmp)


def exercise_a_childs_agent_is_not_asked_for_a_session():
  """A sub-agent's turn is never saved on its own, so its agent is not asked in
  mid-turn, and the conversation it was handed keeps its id."""
  child, tmp = _session(None, agent=_InSession(
    [[TextDelta(text="half an "), ToolUseRequested(id="t", name="r", input={}),
      ToolResultObserved(tool_use_id="t", content="ok")] + _ANSWER]), depth=1)
  try:
    child.autosave_interval_s = 0
    child.conv.meta.agent_session_id = "its own"
    child.run_turn(_user("a task"))
    assert _texts(child.conv)[-1] == ("assistant", "answer")
    assert child.agent.asked == 0, child.agent.asked
    assert child.conv.meta.agent_session_id == "its own"
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_on_a_backend_with_no_session_leaves_none_to_resume():
  """A conversation goes on with a backend that keeps no session. The one on
  record has no such turn, and the model that is resumed from it would lack it
  without a word, so there is none on record after a turn that had something of
  a reply. One that failed at once leaves the id: a prompt with no answer is not
  worth the session. The next turn in a session records its own."""
  failed = [AgentError(message="500", recoverable=True, kind="server")]
  session, tmp = _session(None, agent=_Resumable([_ANSWER]))

  def on(agent):
    """The conversation as it is opened again, with another backend."""
    storage = ConversationStorage(Path(tmp), log=null_out())
    conv = storage.load(session.conv.meta.id)
    again = AgentSession(
      agent=agent, conversation=conv, storage=storage,
      tools=ToolRegistry(log=null_out()), policy=ToolPolicy(default="allow"),
      profile=Profile(name="fake", model="fake"), log=null_out())
    hold_conversation(session=again)
    again.run_turn(_user("again"), CancelToken())
    assert again.turn.settle_result == COMMITTED, again.turn.settle_error
    said, on_disk = again.turn.resume_point, storage.load(conv.meta.id)
    storage.release_lease(again.lease)
    assert conv.meta.agent_session_id == on_disk.meta.agent_session_id
    return said, on_disk.meta.agent_session_id, len(on_disk.messages)

  try:
    session.run_turn(_user(), CancelToken())
    session.storage.release_lease(session.lease)
    for script in (_ANSWER, failed):
      agent = _Resumable([_ANSWER])
      said, on_record, n = on(agent)
      assert (said, on_record) == (("sid-1",), "sid-1"), (said, on_record)
      said, on_record, more = on(_Scripted([script]))
      assert more > n, "the turn is not in the conversation"
      assert (said, on_record) == (
        None, "sid-1" if script is failed else None), (script, said, on_record)
      assert on(_Scripted([_ANSWER]))[:2] == (None, None), "once more"
  finally:
    shutil.rmtree(tmp)


def _on_record(session):
  """The resume id in the two files of the session's conversation, and the
  texts of the messages that are saved with it. Read as a program would that
  comes after a crash, with nothing of this one."""
  conv_dir = session.storage.conv_dir(session.conv.meta.id)
  doc = json.loads((conv_dir / "messages.json").read_text(encoding="utf-8"))
  meta = json.loads((conv_dir / "meta.json").read_text(encoding="utf-8"))
  return (doc["meta"]["agent_session_id"], meta["agent_session_id"],
          [b["data"]["text"] for m in doc["messages"] for b in m["content"]])


def exercise_no_save_of_a_turn_with_no_session_names_an_older_one():
  """A turn on a backend that keeps no session is saved while it runs, and the
  program can be killed any time after that. Once there is something of its
  reply, the session on record lacks it however the turn ends, so from the first
  save that has any of it none is on record. Before that the id stays, and a
  conversation with no id stays without. A backend that keeps a session, but
  cannot say in mid-turn which one the turn runs in, is no such case: the id of
  the earlier session stays beside the half of a reply, and the commit decides.
  (What one that can say does is in
  ``exercise_an_autosave_names_the_session_the_turn_runs_in``. The saves here
  are made from the script, past the session's own, which are the ones that
  ask.)"""
  def autosave():
    assert session.turn.save_snapshot(), "nothing was saved"
    seen.append(_on_record(session))

  def stop():
    session.turn.request_cancel("stop")

  def abandon():
    session.turn.abandon("close")

  boom = RuntimeError("boom")
  ends = {
    "answered": _ANSWER, "crashed": [boom],
    "cut off": [stop, TurnDone(stop_reason="cancelled", finish="cancelled")],
    "unwound": [stop, TurnCancelled()], "abandoned": [abandon] + _ANSWER,
    "failed": [AgentError(message="500", recoverable=True, kind="server")]}
  for how, end in ends.items():
    for kind, before, during, after in (
        (_Scripted, "of old", None, None),
        (_Scripted, None, None, None),
        (_Resumable, "of old", "of old",
         None if how == "abandoned" else "sid-1")):
      # ``during``: from the first of the reply on.
      case, seen = (how, kind.__name__, before), []
      session, tmp = _session(None, agent=kind(
        [[autosave, TextDelta(text="half an "), autosave] + end]))
      try:
        session.conv.meta.agent_session_id = before
        assert session.storage.save(session.conv, lease=session.lease)
        try:
          session.run_turn(_user("a question"))
        except (RuntimeError, TurnCancelled) as e:
          assert e in end, (case, repr(e))
        assert seen == [
          (before, before, ["a question"]),
          (during, during, ["a question", "half an "])], (case, seen)
        assert session.turn.settle_result == COMMITTED, (
          case, session.turn.settle_error)
        assert _on_record(session)[:2] == (after, after), (
          case, _on_record(session))
        assert session.conv.meta.agent_session_id == after, case
      finally:
        shutil.rmtree(tmp)


def exercise_a_prompt_with_no_answer_costs_no_session():
  """A turn on a backend that keeps no session ends with nothing of a reply: a
  wrong key, say, as somebody tries a backend out. The session on record lacks a
  prompt that nobody answered, and is worth more than that. So it stays, on disk
  as well, in mid-turn and after the commit, and whatever else came: a count of
  tokens is no reply. Back on the backend that keeps the session it is there to
  be resumed."""
  def stop():
    session.turn.request_cancel("stop")

  usage = TokenUsage(input=10, output=0)
  error = AgentError(message="401", recoverable=False, kind="auth")
  boom = RuntimeError("boom")
  cancelled = TurnDone(stop_reason="cancelled", finish="cancelled")
  for how, script in {
      "failed": [error], "failed, with a count": [usage, error],
      "crashed": [boom], "unwound": [stop, TurnCancelled()],
      "cut off": [stop, cancelled], "silent": [],
      "refused": [TurnDone(stop_reason="refusal", finish="refusal")]}.items():
    def autosave():
      assert session.turn.save_snapshot(), "nothing was saved"
      seen.append(_on_record(session))

    seen = []
    session, tmp = _session([[autosave] + script])
    try:
      session.conv.meta.agent_session_id = "sid-1"
      try:
        session.run_turn(_user("a question"))
      except (RuntimeError, TurnCancelled) as e:
        assert e in script, (how, repr(e))
      assert session.turn.settle_result == COMMITTED, how
      assert session.turn.resume_point is None, (
        how, session.turn.resume_point)
      kept = ("sid-1", "sid-1", ["a question"])
      assert seen == [kept], (how, seen)
      assert _on_record(session) == kept, (how, _on_record(session))
      assert session.conv.meta.agent_session_id == "sid-1", how
    finally:
      shutil.rmtree(tmp)


def exercise_nothing_of_a_reply_is_saved_beside_the_id_of_an_older_session():
  """Whatever comes first of a reply on a backend that keeps no session -- a
  text, a thought, an image, a tool of the provider's, or a tool round with no
  text -- the first save that can have it has no id, and so has every one after
  it. The turn saves after each piece here."""
  image = ImageEmitted(data=b"png", mime="image/png", caption=None)
  for first in (
      [TextDelta(text="see")], [Thinking(text="hm", signature="")], [image],
      [ServerToolUsed(id="s1", name="web_search", input={})], []):
    case, saved = [type(e).__name__ for e in first] or ["a tool round"], []
    session, tmp = _session([first + _TOOL_ROUND, _ANSWER])
    try:
      _echo_tool(session)
      session.autosave_interval_s = 0
      session.conv.meta.agent_session_id = "of old"
      real = session.storage.save_snapshot

      def recording(conv, **kw):
        status = real(conv, **kw)
        conv_dir = session.storage.conv_dir(session.conv.meta.id)
        doc = json.loads(
          (conv_dir / "messages.json").read_text(encoding="utf-8"))
        meta = json.loads((conv_dir / "meta.json").read_text(encoding="utf-8"))
        saved.append((
          sum(m["role"] == "assistant" for m in doc["messages"]),
          doc["meta"]["agent_session_id"], meta["agent_session_id"]))
        return status

      session.storage.save_snapshot = recording
      session.run_turn(_user())
      assert session.turn.settle_result == COMMITTED, case
      assert len(saved) >= 3 and any(n for n, _a, _b in saved), (case, saved)
      assert all((a, b) == (None, None) for _n, a, b in saved), (case, saved)
    finally:
      shutil.rmtree(tmp)


def exercise_a_child_with_no_session_leaves_the_id_of_the_conversation():
  """A sub-agent on a backend that keeps no session answers. Its turn is never
  committed: its transcript is in the record of its parent. The conversation it
  was launched from keeps the session it is in, and so does what the child was
  handed as a conversation of its own."""
  parent, tmp = _session(None, agent=_Resumable([]))
  child, other = _session([_ANSWER], storage=parent.storage, depth=1)
  try:
    def launch():
      child.conv.meta.agent_session_id = "its own"
      turn = Turn(child.conv.meta.id, parent=parent.turn)
      child.bind_turn(turn)
      child.run_turn(_user("a task"), turn=turn)
      assert turn.settle() == NOT_APPLICABLE

    parent.agent.scripts = [[launch] + _ANSWER]
    parent.run_turn(_user(), CancelToken())
    assert child.turn.resume_point is None, child.turn.resume_point
    assert child.conv.meta.agent_session_id == "its own"
    assert parent.turn.settle_result == COMMITTED
    assert parent.storage.load(
      parent.conv.meta.id).meta.agent_session_id == "sid-1"
  finally:
    shutil.rmtree(tmp)
    shutil.rmtree(other)


def exercise_a_mid_turn_save_is_the_turns_autosave():
  """The session no longer calls storage itself: what it saves mid-turn
  carries the turn's number, and after the close it saves nothing."""
  session, tmp = _session([_TOOL_ROUND, _ANSWER])
  try:
    _echo_tool(session)
    seen = []
    real = session.storage.save_snapshot

    def recording(conv, reindex=True, snapshot=None, lease=None):
      seen.append((snapshot, reindex, session.turn.state))
      return real(conv, reindex=reindex, snapshot=snapshot, lease=lease)

    session.storage.save_snapshot = recording
    session.storage.save = None         # any direct call would raise
    session.run_turn(_user(), CancelToken())
    assert len(seen) >= 2, seen
    assert all(n is not None for n, _r, _s in seen), seen
    numbers = [n for n, _r, _s in seen]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)
    # The tool round's checkpoint, then the final commit.
    assert seen[0][1:] == (False, "running"), seen
    assert seen[-1][1:] == (True, CLOSED), seen
  finally:
    shutil.rmtree(tmp)


# ---- the event contract (agent/base.py) --------------------------------------

def _watched(scripts, register=None):
  """Run one turn and record, for each event delivered, what the
  conversation held at that moment."""
  session, tmp = _session(scripts)
  if register is not None:
    register(session)
  seen = []
  session.on_event = lambda ev: seen.append(
    (type(ev).__name__, getattr(ev, "finish", None), _texts(session.conv)))
  raised = None
  try:
    session.run_turn(_user(), CancelToken())
  except Exception as exc:
    raised = exc
  saved = session.storage.load(session.conv.meta.id)
  shutil.rmtree(tmp)
  return session, seen, saved, raised


def exercise_events_from_the_terminal_on_are_held_until_the_reply_is_in():
  """Rule 2. A consumer that acts on the terminal event finds the turn's
  reply already in the transcript. Events before it arrive as they come."""
  session, seen, saved, _raised = _watched(
    [[TextDelta(text="answer"), TurnDone(stop_reason="end_turn", finish=CLEAN),
      AgentError(message="late", recoverable=True)]])
  whole = [("user", "hi"), ("assistant", "answer")]
  assert seen == [
    ("TextDelta", None, [("user", "hi")]),
    ("TurnDone", CLEAN, whole),
    ("AgentError", None, whole)], seen
  assert _texts(saved) == whole


def exercise_a_boundary_is_delivered_as_it_arrives():
  """Rule 1. A tool round's boundary is not held: it reaches the consumer
  before the tools run."""
  ran = []

  def register(session):
    _echo_tool(session, handler=lambda name, input, cancel, session,
               tool_use_id: ran.append(1) or "ok")

  session, seen, _saved, _raised = _watched([_TOOL_ROUND, _ANSWER], register)
  kinds = [(kind, finish) for kind, finish, _conv in seen]
  assert kinds == [
    ("ToolUseRequested", None), ("TurnDone", "tool_use"),
    ("ToolResultsBatched", None), ("TextDelta", None),
    ("TurnDone", CLEAN)], kinds
  assert seen[1][2] == [("user", "hi")], "the boundary was held back"
  assert ran == [1]


def exercise_an_error_round_answers_its_open_calls_with_the_error():
  """Rules 2 and 8. A response that ends on an error with tool calls open:
  the calls are answered with the error text -- only a cancel answers
  "Cancelled by user." -- and the error is delivered once they are."""
  session, seen, saved, _raised = _watched(
    [[TextDelta(text="calling"),
      ToolUseRequested(id="t1", name="echo", input={}),
      AgentError(message="API 529: overloaded", recoverable=True)]],
    _echo_tool)
  whole = [("user", "hi"), ("assistant", "calling"),
           ("assistant", "tool_use:t1"),
           ("user", "tool_result:t1:API 529: overloaded")]
  assert seen[-1] == ("AgentError", None, whole), seen[-1]
  assert _texts(saved) == whole
  assert saved.messages[-1].content[0].data["is_error"] is True
  assert session.turn.outcome.kind == KIND_PROVIDER_ERROR


def exercise_held_events_are_delivered_when_the_stream_raises():
  session, seen, saved, raised = _watched(
    [[TextDelta(text="answer"), TurnDone(stop_reason="end_turn", finish=CLEAN),
      RuntimeError("boom")]])
  assert "boom" in str(raised)
  assert seen[-1] == ("TurnDone", CLEAN,
                      [("user", "hi"), ("assistant", "answer")]), seen
  assert len([s for s in seen if s[0] == "TurnDone"]) == 1
  assert session.turn.outcome.kind == KIND_CRASHED


def exercise_a_raw_tool_use_beside_a_canonical_cap_is_the_cap():
  """Rule 4 (M22). The canonical finish decides: no tool runs and the model
  is not asked again."""
  ran = []

  def register(session):
    _echo_tool(session, handler=lambda name, input, cancel, session,
               tool_use_id: ran.append(1) or "ok")

  session, seen, saved, _raised = _watched(
    [[ToolUseRequested(id="t1", name="echo", input={}),
      TurnDone(stop_reason="tool_use", finish="cap")], _ANSWER], register)
  assert ran == [], "a tool ran after a terminal"
  assert session.agent.calls == 1, "the model was asked again after a terminal"
  out = session.turn.outcome
  assert (out.kind, out.finish) == (KIND_FINISHED, "cap"), out
  # The open call is answered, and not as a cancel.
  texts = _texts(saved)
  assert texts[:2] == [("user", "hi"), ("assistant", "tool_use:t1")], texts
  assert texts[2][1].startswith("tool_result:t1:"), texts
  assert "Cancelled by user" not in texts[2][1], texts


def exercise_a_canonical_tool_round_is_a_boundary_whatever_the_raw_reason():
  """The other way round: the canonical finish says tool round, so the tools
  are dispatched and the model is asked again."""
  session, tmp = _session([[ToolUseRequested(id="t1", name="echo", input={}),
                            TurnDone(stop_reason="end_turn", finish="tool_use")],
                           _ANSWER])
  try:
    _echo_tool(session)
    session.run_turn(_user(), CancelToken())
    out = session.turn.outcome
    assert (out.kind, out.finish, out.rounds) == (KIND_FINISHED, CLEAN, 2), out
    assert _texts(session.conv) == [
      ("user", "hi"), ("assistant", "tool_use:t1"),
      ("user", "tool_result:t1:ok"), ("assistant", "answer")]
  finally:
    shutil.rmtree(tmp)


def exercise_nothing_is_dispatched_after_an_error_in_the_same_response():
  """Rule 4. A boundary followed by an error in one response: the response
  ended on the error, so no tool runs and the model is not asked again."""
  ran = []

  def register(session):
    _echo_tool(session, handler=lambda name, input, cancel, session,
               tool_use_id: ran.append(1) or "ok")

  session, seen, saved, _raised = _watched(
    [_TOOL_ROUND + [AgentError(message="API 529: overloaded")], _ANSWER],
    register)
  assert ran == [] and session.agent.calls == 1, (ran, session.agent.calls)
  assert session.turn.outcome.kind == KIND_PROVIDER_ERROR
  assert _texts(saved)[-1] == (
    "user", "tool_result:t1:API 529: overloaded"), _texts(saved)
  # The boundary came before the error and was delivered as it arrived.
  assert [k for k, _f, _c in seen] == [
    "ToolUseRequested", "TurnDone", "AgentError"], seen


def exercise_a_cancel_answers_cancelled_by_user():
  """Rule 8, the other half: the agent's own cancelled terminal with a tool
  call open."""
  session, seen, saved, _raised = _watched(
    [[ToolUseRequested(id="t1", name="echo", input={}),
      TurnDone(stop_reason="cancelled", finish="cancelled")]], _echo_tool)
  assert _texts(saved)[-1] == ("user", "tool_result:t1:Cancelled by user."), \
    _texts(saved)


# ---- tool approvals belong to the turn that asked ----------------------------

class _Asking:
  """A session whose ``echo`` tool needs an approval, driven from the test's
  thread: its cards arrive in ``cards`` and its tool runs in ``ran``. Turns
  run on daemon threads, so that a worker nobody woke fails the test and does
  not hang it."""

  def __init__(self, scripts):
    self.session, self.tmp = _session(scripts, policy="ask")
    self.ran = []
    _echo_tool(self.session, handler=lambda name, input, cancel, session,
               tool_use_id: self.ran.append(tool_use_id) or "ok")
    self.cards = queue.Queue()
    self.shown = []
    self.session.on_event = self._on_event

  def _on_event(self, event):
    if isinstance(event, ToolApprovalRequest):
      self.shown.append(event)
      self.cards.put(event)

  def start(self, text="hi"):
    turn = self.session.new_turn()
    turn.raised = []

    def run():
      try:
        self.session.run_turn(_user(text), turn=turn)
      except Exception as exc:
        turn.raised.append(exc)

    turn.worker = threading.Thread(target=run, daemon=True)
    turn.worker.start()
    return turn

  def finish(self, turn):
    """The worker returns by itself; then the driver's part of the end."""
    turn.worker.join(10)
    assert not turn.worker.is_alive(), "the worker was never woken"
    assert not turn.raised, turn.raised
    turn.settle()
    slot_for(self.session.agent).free(turn)
    return turn.outcome

  def respond(self, request, decision="approve", remember="none"):
    """What the runner does with a click, in its order."""
    response = ToolApprovalResponse(
      request_id=request.request_id, decision=decision, remember=remember)
    self.session.record_approval_remember(response)
    return self.session.approvals.submit(response)

  def around_the_wait(self, before=None, after=None):
    """Call ``before(request)`` just before the worker registers its request
    and ``after()`` once its wait is over."""
    real = self.session._await_approval

    def wrapped(req):
      if before is not None:
        before(req)
      try:
        return real(req)
      finally:
        if after is not None:
          after()

    self.session._await_approval = wrapped


def exercise_a_cancel_just_before_an_approval_is_registered_shows_no_card():
  asking = _Asking([_TOOL_ROUND, _ANSWER])
  gate = _Gate()
  try:
    asking.around_the_wait(before=lambda req: gate())
    turn = asking.start()
    assert gate.reached.wait(10)
    turn.request_cancel("stop")
    gate.release.set()
    outcome = asking.finish(turn)
    assert outcome.kind == KIND_CANCELLED, outcome
    assert asking.shown == [], "a card for a turn that was already cancelled"
    assert asking.ran == [] and asking.session.agent.calls == 1
    assert _texts(asking.session.conv)[-1] == (
      "user", "tool_result:t1:Cancelled by user")
  finally:
    gate.release.set()
    shutil.rmtree(asking.tmp)


def exercise_a_cancel_stops_a_tool_whose_approval_is_remembered():
  """No card is needed, so nothing waits and nothing is there to be woken:
  the tool must still not run once the cancel is in."""
  asking = _Asking([_TOOL_ROUND, _ANSWER, _TOOL_ROUND, _ANSWER])
  gate = _Gate()
  session = asking.session
  try:
    first = asking.start()
    assert asking.respond(asking.cards.get(timeout=10), remember="tool")
    assert asking.finish(first).kind == KIND_FINISHED
    assert asking.ran == ["t1"]
    real = session.policy.resolve

    def resolve(name):
      decision = real(name)
      assert decision == "allow", decision
      gate()
      return decision

    session.policy.resolve = resolve
    second = asking.start("again")
    assert gate.reached.wait(10)
    second.request_cancel("stop")
    gate.release.set()
    outcome = asking.finish(second)
    assert outcome.kind == KIND_CANCELLED, outcome
    assert asking.ran == ["t1"], "the tool ran after the cancel"
    assert len(asking.shown) == 1, "a remembered tool asked again"
  finally:
    gate.release.set()
    shutil.rmtree(asking.tmp)


def exercise_registering_an_approval_races_a_cancel():
  """Each order on its own, then both let go at once, over and over. No order
  leaves the worker waiting, and none runs the tool."""
  for order in ["cancel first", "card first"] + ["at once"] * 25:
    asking = _Asking([_TOOL_ROUND, _ANSWER])
    barrier = threading.Barrier(2)
    asked, cancelled = [], threading.Event()

    def before(req):
      asked.append(req)
      if order == "cancel first":
        assert cancelled.wait(10)
      elif order == "at once":
        barrier.wait(10)

    try:
      asking.around_the_wait(before=before)
      turn = asking.start()
      if order == "card first":
        asking.cards.get(timeout=10)
      elif order == "at once":
        barrier.wait(10)
      else:
        assert _wait_for(lambda: asked)
      turn.request_cancel("stop")
      cancelled.set()
      assert asking.respond(asked[0]) is False, order
      assert asking.finish(turn).kind == KIND_CANCELLED, order
      if order != "at once":
        assert len(asking.shown) == (order == "card first"), order
      assert asking.ran == [], order
    finally:
      cancelled.set()
      shutil.rmtree(asking.tmp)


def _wait_for(predicate, seconds=10):
  deadline = time.monotonic() + seconds
  while not predicate() and time.monotonic() < deadline:
    time.sleep(0.005)
  return predicate()


def exercise_an_answer_to_a_finished_turns_card_leaves_the_next_turn_alone():
  asking = _Asking([_TOOL_ROUND, _TOOL_ROUND, _ANSWER])
  session = asking.session
  try:
    first = asking.start()
    old = asking.cards.get(timeout=10)
    first.request_cancel("stop")
    assert asking.finish(first).kind == KIND_CANCELLED
    second = asking.start("again")
    current = asking.cards.get(timeout=10)
    assert asking.respond(old, remember="tool") is False
    assert session.policy.resolve("echo") == "ask", \
      "a click on a finished turn's card gave a standing approval"
    assert session.approvals.owns(current.request_id)
    assert not session.approvals.owns(old.request_id)
    assert second.state == RUNNING and asking.ran == []
    assert asking.respond(current) is True
    assert asking.finish(second).kind == KIND_FINISHED
    assert asking.ran == ["t1"]
  finally:
    shutil.rmtree(asking.tmp)


def exercise_a_click_that_races_a_cancel_still_records_always_allow():
  asking = _Asking([_TOOL_ROUND, _ANSWER])
  gate = _Gate()
  session = asking.session
  try:
    asking.around_the_wait(after=gate)       # hold the turn short of its close
    turn = asking.start()
    card = asking.cards.get(timeout=10)
    turn.request_cancel("stop")
    assert gate.reached.wait(10), "the cancel did not wake the worker"
    assert turn.state == CANCELLING
    assert session.policy.resolve("echo") == "ask"
    assert asking.respond(card, remember="tool") is False
    assert session.policy.resolve("echo") == "allow"
    gate.release.set()
    assert asking.finish(turn).kind == KIND_CANCELLED
    assert asking.ran == []
  finally:
    gate.release.set()
    shutil.rmtree(asking.tmp)


def exercise_each_turns_approval_works_with_nothing_reset_in_between():
  """The session attaches each turn to the coordinator as it starts it, and
  that is all it takes."""
  asking = _Asking([_TOOL_ROUND, _ANSWER, _TOOL_ROUND, _ANSWER])
  turns, attached, attach = [], [], asking.session.approvals.attach
  asking.session.approvals.attach = lambda turn: (
    attached.append(turn), attach(turn))
  try:
    for text in ("one", "two"):
      turn = asking.start(text)
      turns.append(turn)
      assert asking.respond(asking.cards.get(timeout=10)) is True
      outcome = asking.finish(turn)
      assert (outcome.kind, outcome.finish) == (KIND_FINISHED, CLEAN), outcome
    assert asking.ran == ["t1", "t1"]
    assert attached == turns, (attached, turns)
  finally:
    shutil.rmtree(asking.tmp)


def exercise_a_turn_that_finishes_was_never_asked_to_cancel():
  session, tmp = _session([_ANSWER])
  try:
    hooks, states = [], []
    turn = session.new_turn()
    turn.on_cancel(lambda: hooks.append(1))
    # Asked on the way out, just before the turn is closed.
    session.agent.resume_point = lambda: states.append(turn.state)
    session.run_turn(_user(), turn=turn)
    assert states == [RUNNING], states
    assert hooks == [] and not turn.cancel.is_set()
    assert turn.outcome.kind == KIND_FINISHED
    assert turn.outcome.driver_cancel == "", turn.outcome
  finally:
    shutil.rmtree(tmp)


def exercise_a_deny_and_stop_cancels_the_turn_it_answers():
  """The session itself asks the turn for the cancel: the answer goes to the
  coordinator alone, with no runner to follow it up."""
  asking = _Asking([[ToolUseRequested(id="t1", name="echo", input={}),
                     ToolUseRequested(id="t2", name="echo", input={}),
                     TurnDone(stop_reason="tool_use", finish="tool_use")],
                    _ANSWER])
  gate = _Gate()
  session = asking.session
  asked = []
  turn = None
  try:
    asking.around_the_wait(before=asked.append)
    session.tool_round_note = lambda agent, messages: gate()
    turn = asking.start()
    hooks = []
    turn.on_cancel(lambda: hooks.append(turn.state))
    card = asking.cards.get(timeout=10)
    assert session.approvals.submit(ToolApprovalResponse(
      request_id=card.request_id, decision="deny_and_stop")) is True
    # Held after the round's dispatch, before the turn is closed.
    assert gate.reached.wait(10), "the round was never finished"
    assert turn.state == CANCELLING, turn.state
    assert hooks == [CANCELLING], "the cancel hooks have not run"
    gate.release.set()
    outcome = asking.finish(turn)
    assert outcome.kind == KIND_CANCELLED, outcome
    assert outcome.driver_cancel == "deny_and_stop", outcome
    assert asked == [card], "a second approval was asked for"
    assert asking.shown == [card] and asking.cards.empty(), "a second card"
    assert asking.ran == [], "a tool ran"
    assert session.agent.calls == 1, "the model was asked again"
    saved = session.storage.load(session.conv.meta.id)
    assert _texts(saved) == [
      ("user", "hi"),
      ("assistant", "tool_use:t1"), ("assistant", "tool_use:t2"),
      ("user", "tool_result:t1:Denied by user policy"),
      ("user", "tool_result:t2:Cancelled before dispatch")], _texts(saved)
  finally:
    gate.release.set()
    if turn is not None:
      turn.worker.join(10)             # it may still be writing
    shutil.rmtree(asking.tmp)


# ---- questions belong to the turn that asked ---------------------------------

_QUESTIONS = [{"question": "Q", "options": [{"label": "A"}, {"label": "B"}]}]


def _question_round(call_id="q1"):
  return [ToolUseRequested(id=call_id, name="phenix_ask_user_question",
                           input={"questions": _QUESTIONS}),
          TurnDone(stop_reason="tool_use", finish="tool_use")]


class _Questioning(_Asking):
  """A session whose model asks the user a question, driven as ``_Asking``
  is: the question cards arrive in ``cards``."""

  def __init__(self, scripts, policy="allow"):
    self.session, self.tmp = _session(scripts, policy=policy)
    register_ask_user_question(self.session.tools)
    self.cards = queue.Queue()
    self.shown = []
    self.session.on_event = self._on_event

  def _on_event(self, event):
    if isinstance(event, AskUserQuestionRequested):
      self.shown.append(event)
      self.cards.put(event)

  def answer(self, card, answers):
    return self.session.submit_question_answer(card.request_id, answers)

  def pending(self, card):
    return self.session.turn.owns_interaction(card.request_id)

  def around_the_wait(self, before=None, after=None):
    real = self.session._await_question_answer

    def wrapped(request_id, questions):
      if before is not None:
        before(request_id)
      try:
        return real(request_id, questions)
      finally:
        if after is not None:
          after()

    self.session._await_question_answer = wrapped

  def results(self):
    """Each tool result of the conversation, as (tool call, text)."""
    return [(b.data["tool_use_id"], b.data["content"][0].data["text"])
            for m in self.session.conv.messages for b in m.content
            if b.type == "tool_result"]


def _answered(call_id, answers):
  return (call_id, json.dumps(answers, indent=2))


def exercise_a_question_is_answered_through_the_turn():
  asking = _Questioning([_question_round(), _ANSWER])
  try:
    turn = asking.start()
    card = asking.cards.get(timeout=10)
    assert card.questions == _QUESTIONS and asking.pending(card)
    assert asking.answer(card, {"Q": "A"}) is True
    assert asking.answer(card, {"Q": "B"}) is False, "answered twice"
    assert asking.finish(turn).kind == KIND_FINISHED
    assert asking.results() == [_answered("q1", {"Q": "A"})], asking.results()
    assert asking.answer(card, {"Q": "B"}) is False, "the turn is over"
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_an_answer_before_any_turn_is_refused():
  asking = _Questioning([])
  try:
    assert asking.session.submit_question_answer("q1", {"Q": "A"}) is False
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_a_cancel_just_before_a_question_is_registered_shows_no_card():
  asking = _Questioning([_question_round(), _ANSWER])
  gate = _Gate()
  try:
    asking.around_the_wait(before=lambda request_id: gate())
    turn = asking.start()
    assert gate.reached.wait(10)
    turn.request_cancel("stop")
    gate.release.set()
    outcome = asking.finish(turn)
    assert outcome.kind == KIND_CANCELLED, outcome
    assert asking.shown == [], "a card for a turn that was already cancelled"
    assert asking.session.agent.calls == 1
    assert asking.results() == [("q1", "Cancelled during execution")]
  finally:
    gate.release.set()
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_a_cancel_wakes_a_worker_waiting_on_a_question():
  asking = _Questioning([_question_round(), _ANSWER])
  try:
    turn = asking.start()
    card = asking.cards.get(timeout=10)
    turn.request_cancel("stop")
    outcome = asking.finish(turn)
    assert outcome.kind == KIND_CANCELLED, outcome
    assert outcome.driver_cancel == "stop"
    assert asking.results() == [("q1", "Cancelled during execution")]
    assert asking.answer(card, {"Q": "A"}) is False
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_registering_a_question_races_a_cancel():
  """Each order on its own, then both let go at once, over and over. No order
  leaves the worker waiting."""
  for order in ["cancel first", "card first"] + ["at once"] * 25:
    asking = _Questioning([_question_round(), _ANSWER])
    barrier = threading.Barrier(2)
    asked, cancelled = [], threading.Event()

    def before(request_id):
      asked.append(request_id)
      if order == "cancel first":
        assert cancelled.wait(10)
      elif order == "at once":
        barrier.wait(10)

    try:
      asking.around_the_wait(before=before)
      turn = asking.start()
      if order == "card first":
        asking.cards.get(timeout=10)
      elif order == "at once":
        barrier.wait(10)
      else:
        assert _wait_for(lambda: asked)
      turn.request_cancel("stop")
      cancelled.set()
      assert asking.session.submit_question_answer(
        asked[0], {"Q": "A"}) is False, order
      assert asking.finish(turn).kind == KIND_CANCELLED, order
      if order != "at once":
        assert len(asking.shown) == (order == "card first"), order
    finally:
      cancelled.set()
      shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_an_answer_to_a_finished_turns_question_leaves_the_next_alone():
  asking = _Questioning([_question_round(), _question_round("q2"), _ANSWER])
  try:
    first = asking.start()
    old = asking.cards.get(timeout=10)
    first.request_cancel("stop")
    assert asking.finish(first).kind == KIND_CANCELLED
    second = asking.start("again")
    current = asking.cards.get(timeout=10)
    assert asking.answer(old, {"Q": "old"}) is False
    assert asking.pending(current) and second.state == RUNNING
    assert asking.answer(current, {"Q": "B"}) is True
    assert asking.finish(second).kind == KIND_FINISHED
    assert asking.results() == [("q1", "Cancelled during execution"),
                                _answered("q2", {"Q": "B"})], asking.results()
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_a_question_answer_does_not_answer_an_approval():
  asking = _Asking([_TOOL_ROUND, _ANSWER])
  session = asking.session
  try:
    turn = asking.start()
    card = asking.cards.get(timeout=10)
    assert session.submit_question_answer(card.request_id, {"Q": "A"}) is False
    assert session.approvals.owns(card.request_id), \
      "the approval was taken for a question"
    assert turn.state == RUNNING
    assert asking.respond(card) is True
    assert asking.finish(turn).kind == KIND_FINISHED and asking.ran == ["t1"]
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_an_answer_with_nothing_pending_reaches_no_question():
  """An answer that comes between two turns, or in the second one before its
  first question or between its two questions, is refused. Each question is
  still shown and waits for its own answer."""
  before = _Gate()
  between = _Gate()
  asking = _Questioning(
    [_question_round("q0"), _ANSWER, [before] + _question_round("q1"),
     [between] + _question_round("q2"), _ANSWER])
  try:
    first = asking.start()
    card = asking.cards.get(timeout=10)
    assert asking.answer(card, {"Q": "0"}) is True
    asking.finish(first)
    assert asking.answer(card, {"Q": "stray"}) is False, "between the turns"
    turn = asking.start("again")
    for gate, answers in ((before, {"Q": "A"}), (between, {"Q": "B"})):
      assert gate.reached.wait(10)
      # To the question asked last: the first turn's, then this turn's own.
      assert asking.answer(card, {"Q": "stray"}) is False, answers
      gate.release.set()
      card = asking.cards.get(timeout=10)
      assert asking.answer(card, answers) is True, "the question did not wait"
    assert asking.finish(turn).kind == KIND_FINISHED
    assert asking.results() == [_answered("q0", {"Q": "0"}),
                                _answered("q1", {"Q": "A"}),
                                _answered("q2", {"Q": "B"})], asking.results()
  finally:
    before.release.set()
    between.release.set()
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise_only_the_turn_answers_or_cancels_a_question():
  """There is no queue beside the turn that an answer or a cancel could be
  put on."""
  from qttbx.widgets.chat.agent import tools as tools_module
  asking = _Questioning([])
  try:
    assert not hasattr(asking.session, "question_queue")
    assert not hasattr(session_module, "_QuestionQueue")
    assert not hasattr(tools_module, "_Cancelled")
  finally:
    shutil.rmtree(asking.tmp, ignore_errors=True)


def exercise():
  exercise_events_from_the_terminal_on_are_held_until_the_reply_is_in()
  exercise_a_boundary_is_delivered_as_it_arrives()
  exercise_an_error_round_answers_its_open_calls_with_the_error()
  exercise_held_events_are_delivered_when_the_stream_raises()
  exercise_a_raw_tool_use_beside_a_canonical_cap_is_the_cap()
  exercise_a_canonical_tool_round_is_a_boundary_whatever_the_raw_reason()
  exercise_nothing_is_dispatched_after_an_error_in_the_same_response()
  exercise_a_cancel_answers_cancelled_by_user()
  exercise_run_turn_makes_closes_and_settles_its_own_turn()
  exercise_a_close_that_raises_still_settles_the_turn_run_turn_made()
  exercise_a_turn_whose_own_snapshot_fails_is_settled_as_failed()
  exercise_a_driver_whose_turn_has_no_snapshot_gets_its_agent_back()
  exercise_a_failed_save_that_cannot_be_logged_gives_the_agent_back()
  exercise_a_turn_in_a_project_that_cannot_be_written_shows_no_failure()
  exercise_an_image_that_cannot_be_stored_costs_no_more_than_the_image()
  exercise_a_log_that_cannot_be_written_costs_no_turn()
  exercise_a_backends_own_loop_goes_on_without_an_image()
  exercise_a_turn_with_an_image_in_a_project_that_cannot_be_written()
  exercise_the_cancel_argument_is_optional()
  exercise_a_turn_the_driver_made_is_left_for_it_to_settle()
  exercise_a_second_worker_on_the_agent_raises()
  exercise_an_abandoned_turn_saves_its_partial_reply_once()
  exercise_an_abandoned_turn_answers_its_open_tool_calls()
  exercise_a_turn_abandoned_inside_a_tool_call_answers_it()
  exercise_a_turn_abandoned_in_its_second_tool_keeps_the_first_result()
  exercise_a_result_changed_after_the_turn_was_cut_off_is_saved_as_it_was()
  exercise_an_abandoned_batch_keeps_every_kind_of_answer_it_has()
  exercise_a_crash_in_the_dispatch_keeps_the_results_it_has()
  exercise_a_stopped_batch_that_is_cut_off_keeps_each_cancelled_answer()
  exercise_an_autosave_under_way_is_all_there_is_when_the_snapshot_fails()
  exercise_a_batch_that_is_complete_is_delivered_and_answered_once()
  exercise_a_turn_abandoned_after_its_tool_results_answers_nothing_twice()
  exercise_a_turn_abandoned_after_its_calls_were_answered_adds_no_second()
  exercise_a_closed_turn_leaves_the_conversations_metadata_alone()
  exercise_a_turn_closed_before_its_worker_starts_changes_nothing()
  exercise_a_turn_closed_before_the_call_is_not_run()
  exercise_a_session_runs_a_turn_made_elsewhere()
  exercise_a_turn_gets_its_reply_record_with_the_rest_of_its_binding()
  exercise_a_top_level_turn_made_elsewhere_is_committed()
  exercise_a_child_closed_by_its_parent_publishes_nothing_more()
  exercise_one_function_says_what_a_turn_done_is()
  exercise_the_outcome_of_a_tool_round_and_an_answer()
  exercise_the_outcome_of_a_provider_error()
  exercise_the_outcome_of_a_response_with_no_terminal_event()
  exercise_an_error_after_a_clean_answer_is_a_late_error()
  exercise_the_first_terminal_and_the_last_error_state_the_outcome()
  exercise_a_stream_that_raises_is_a_crash_and_the_answer_is_saved()
  exercise_a_cancel_that_unwinds_the_stream_drops_the_aborted_response()
  exercise_a_tool_that_raises_is_not_a_crash()
  exercise_a_result_that_cannot_be_serialized_is_that_calls_error()
  exercise_the_outcome_of_each_cancel_short_circuit()
  exercise_the_outcome_of_the_sessions_cap()
  exercise_a_childs_turn_has_nothing_to_commit()
  exercise_a_session_without_storage_has_nothing_to_commit()
  exercise_the_turn_presents_the_sessions_lease()
  exercise_a_failed_commit_does_not_stop_the_next_turn()
  exercise_the_session_asks_the_agent_for_its_resume_point()
  exercise_an_autosave_names_the_session_the_turn_runs_in()
  exercise_a_turn_that_is_over_records_no_session_it_ran_in()
  exercise_a_childs_agent_is_not_asked_for_a_session()
  exercise_a_turn_on_a_backend_with_no_session_leaves_none_to_resume()
  exercise_no_save_of_a_turn_with_no_session_names_an_older_one()
  exercise_a_prompt_with_no_answer_costs_no_session()
  exercise_nothing_of_a_reply_is_saved_beside_the_id_of_an_older_session()
  exercise_a_child_with_no_session_leaves_the_id_of_the_conversation()
  exercise_a_mid_turn_save_is_the_turns_autosave()
  exercise_a_cancel_just_before_an_approval_is_registered_shows_no_card()
  exercise_a_cancel_stops_a_tool_whose_approval_is_remembered()
  exercise_registering_an_approval_races_a_cancel()
  exercise_an_answer_to_a_finished_turns_card_leaves_the_next_turn_alone()
  exercise_a_click_that_races_a_cancel_still_records_always_allow()
  exercise_each_turns_approval_works_with_nothing_reset_in_between()
  exercise_a_turn_that_finishes_was_never_asked_to_cancel()
  exercise_a_deny_and_stop_cancels_the_turn_it_answers()
  exercise_a_question_is_answered_through_the_turn()
  exercise_an_answer_before_any_turn_is_refused()
  exercise_a_cancel_just_before_a_question_is_registered_shows_no_card()
  exercise_a_cancel_wakes_a_worker_waiting_on_a_question()
  exercise_registering_a_question_races_a_cancel()
  exercise_an_answer_to_a_finished_turns_question_leaves_the_next_alone()
  exercise_a_question_answer_does_not_answer_an_approval()
  exercise_an_answer_with_nothing_pending_reaches_no_question()
  exercise_only_the_turn_answers_or_cancels_a_question()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

"""``QtAgentRunner`` and the turn it makes.

The runner makes the turn and keeps it. Its worker makes the final commit
before it reports that it has finished, so by ``idle`` the turn is settled
and the agent is ready. ``shutdown`` decides what to do from the worker's
state and the turn's, not from whether ``idle`` was seen.
"""

import contextlib
import errno
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from libtbx.utils import format_cpu_times, null_out

try:
  from qttbx.qt import QtCore, QtWidgets
except ImportError:
  print("Skipped: *: PySide2/PySide6 not available")
  print("OK")
  sys.exit(0)

from qttbx.regression.chat_test_support import hold_conversation
from qttbx.widgets.chat.agent.base import Agent, ToolSpec
from qttbx.widgets.font_init import init_default_app_font
from qttbx.widgets.chat.agent.conversation import (
  ContentBlock, Conversation, Message, now)
from qttbx.widgets.chat.agent.events import (
  CLEAN, TextDelta, ToolUseRequested, TurnDone)
from qttbx.widgets.chat.agent.runner import QtAgentRunner
from qttbx.widgets.chat.agent.session import AgentSession
from qttbx.widgets.chat.agent import storage as storage_module
from qttbx.widgets.chat.agent.storage import ConversationStorage
from qttbx.widgets.chat.agent.tools import (
  ToolApprovalRequest, ToolApprovalResponse, ToolPolicy, ToolRegistry,
  register_ask_user_question)
from qttbx.widgets.chat.agent.turn import (
  CLOSED, COMMITTED, FAILED, KIND_ABANDONED, KIND_CANCELLED, KIND_CRASHED,
  KIND_FINISHED, NOT_APPLICABLE, RUNNING, SETTLED, Turn, slot_for)


class _Gate:
  def __init__(self):
    self.reached = threading.Event()
    self.release = threading.Event()

  def __call__(self):
    self.reached.set()
    assert self.release.wait(30), "the gate was never released"


class _Scripted(Agent):
  """One list of events for each response; a callable in a list is called.
  It looks at the cancel token only where ``heeds_cancel`` says so."""
  name = "scripted"
  model = "scripted-1"

  def __init__(self, scripts, heeds_cancel=False):
    self.scripts = list(scripts)
    self.calls = 0
    self.heeds_cancel = heeds_cancel

  def stream_turn(self, conversation, tools, cancel):
    script = self.scripts[self.calls]
    self.calls += 1
    for item in script:
      if self.heeds_cancel and cancel.is_set():
        return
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


_ANSWER = [TextDelta(text="answer"),
           TurnDone(stop_reason="end_turn", finish=CLEAN)]


def _app():
  app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
  init_default_app_font(app)
  return app


def _runner(scripts, tmp, agent=None, policy="allow", heeds_cancel=False):
  storage = ConversationStorage(project_dir=tmp, log=null_out())
  conv = Conversation.new(profile_name="t", model="scripted-1")
  session = AgentSession(
    agent=agent if agent is not None else _Scripted(scripts, heeds_cancel),
    conversation=conv, storage=storage, tools=ToolRegistry(log=null_out()),
    policy=ToolPolicy(default=policy), profile=None, log=null_out())
  hold_conversation(session=session)
  return QtAgentRunner(session), session


def _user(text="hi"):
  return Message(role="user", timestamp=now(),
                 content=[ContentBlock(type="text", data={"text": text})])


def _pump(app, ms=150):
  timer = QtCore.QElapsedTimer()
  timer.start()
  while timer.elapsed() < ms:
    app.processEvents(QtCore.QEventLoop.AllEvents, 25)


def _spin(ms=150):
  """Run a real event loop for a while. Unlike ``processEvents`` at the top
  level, it also carries out deletions queued with ``deleteLater``."""
  loop = QtCore.QEventLoop()
  QtCore.QTimer.singleShot(ms, loop.quit)
  loop.exec_()


def _pump_until(app, predicate, ms=5000):
  timer = QtCore.QElapsedTimer()
  timer.start()
  while timer.elapsed() < ms:
    app.processEvents(QtCore.QEventLoop.AllEvents, 25)
    if predicate():
      return True
  # A bool: a caller that waits on a list must not see it filled later.
  return bool(predicate())


def _texts(conv):
  return [(m.role, b.data["text"]) for m in conv.messages
          for b in m.content if b.type == "text"]


def exercise_the_worker_settles_before_it_reports_that_it_has_finished():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session = _runner([_ANSWER], tmp)
    assert runner.turn is None
    seen = []
    runner.turn_done.connect(lambda ev: seen.append(("turn_done", None)))
    runner.idle.connect(lambda: seen.append((
      "idle", (runner.turn.state, runner.turn.settle_result,
               slot_for(session.agent).ready()))))
    assert runner.start_turn(_user()) is True
    turn = runner.turn
    assert isinstance(turn, Turn), "the runner makes the turn when it starts"
    assert _pump_until(app, lambda: any(s[0] == "idle" for s in seen))
    assert session.turn is turn, "the session ran another turn than the runner's"
    assert seen == [("turn_done", None),
                    ("idle", (SETTLED, COMMITTED, True))], seen
    assert turn.outcome.kind == KIND_FINISHED and turn.outcome.finish == CLEAN
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer")]
    assert turn.drained
  finally:
    shutil.rmtree(tmp)


def exercise_a_turn_is_refused_while_the_agent_is_not_ready():
  """A second runner on the same agent, as after a switch of conversation:
  while the first one's worker is live, a start is refused as busy and
  nothing is touched."""
  app = _app()
  tmp, tmp2 = tempfile.mkdtemp(), tempfile.mkdtemp()
  gate = _Gate()
  try:
    agent = _Scripted([[TextDelta(text="one"), gate] + _ANSWER, _ANSWER])
    first, first_session = _runner(None, tmp, agent=agent)
    second, second_session = _runner(None, tmp2, agent=agent)
    assert first.start_turn(_user()) is True
    assert gate.reached.wait(10)
    assert second.agent_ready() is False
    assert second.start_turn(_user("two")) is False
    assert second.turn is None and second_session.conv.messages == []
    assert agent.calls == 1
    gate.release.set()
    done = []
    first.idle.connect(lambda: done.append(1))
    assert _pump_until(app, lambda: done)
    assert second.agent_ready() is True
    assert second.start_turn(_user("two")) is True
    second.idle.connect(lambda: done.append(2))
    assert _pump_until(app, lambda: 2 in done)
    assert second.turn.settle_result == COMMITTED
  finally:
    gate.release.set()
    shutil.rmtree(tmp)
    shutil.rmtree(tmp2)


def exercise_stop_is_a_cancel_request_on_the_turn():
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()
  try:
    runner, session = _runner(
      [[TextDelta(text="part"), gate, TextDelta(text="ial")] + _ANSWER], tmp,
      heeds_cancel=True)
    ran = []
    idle = []
    runner.idle.connect(lambda: idle.append(1))
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    runner.turn.on_cancel(lambda: ran.append("hook"))
    runner.cancel()
    assert runner.turn.state == "cancelling" and ran == ["hook"]
    gate.release.set()
    assert _pump_until(app, lambda: idle)
    out = runner.turn.outcome
    assert out.driver_cancel == "stop", out
    assert runner.turn.settle_result == COMMITTED
    # Idle: nothing to cancel, and nothing is recorded on the finished turn.
    taken = runner.turn.take_disposition()
    runner.cancel()
    assert taken.driver_cancel == "stop"
  finally:
    gate.release.set()
    shutil.rmtree(tmp)


def exercise_deny_and_stop_goes_through_the_turn():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session = _runner(
      [[ToolUseRequested(id="t1", name="echo", input={}),
        TurnDone(stop_reason="tool_use", finish="tool_use")], _ANSWER],
      tmp, policy="ask")
    session.tools.register_builtin(
      spec=ToolSpec(name="echo", description="d",
                    input_schema={"type": "object"}),
      handler=lambda name, input, cancel, session, tool_use_id: "ok",
      risk="write")
    requests, idle = [], []
    runner.tool_use_requested.connect(
      lambda ev: requests.append(ev) if isinstance(ev, ToolApprovalRequest)
      else None)
    runner.idle.connect(lambda: idle.append(1))
    runner.start_turn(_user())
    assert _pump_until(app, lambda: requests)
    runner.submit_approval(ToolApprovalResponse(
      request_id=requests[0].request_id, decision="deny_and_stop"))
    assert _pump_until(app, lambda: idle)
    out = runner.turn.outcome
    assert out.kind == KIND_CANCELLED and out.driver_cancel == "deny_and_stop"
    assert session.agent.calls == 1, "the model was asked again after a stop"
  finally:
    shutil.rmtree(tmp)


def exercise_shutdown_while_completion_is_queued_settles_nothing_again():
  """The worker has returned and settled; its ``finished`` is still queued
  for this thread. ``shutdown`` records the close as a veto and abandons
  nothing, and the queued completion, delivered afterward, changes nothing."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session = _runner([_ANSWER], tmp)
    idle = []
    runner.idle.connect(lambda: idle.append(1))
    commits = []
    real = session.storage.save_snapshot

    def counting(conv, reindex=True, snapshot=None, lease=None):
      commits.append(reindex)
      return real(conv, reindex=reindex, snapshot=snapshot, lease=lease)

    session.storage.save_snapshot = counting
    runner.start_turn(_user())
    assert runner.wait_for_idle(5000)          # the worker has returned
    turn = runner.turn
    assert turn.state == SETTLED and commits == [True]
    runner.shutdown(timeout_ms=2000)           # no events were processed yet
    assert turn.outcome.kind == KIND_FINISHED, "a settled turn was abandoned"
    assert turn.outcome.driver_cancel == "close", "kept as a veto"
    assert turn.state == SETTLED and commits == [True]
    assert runner.is_busy() is False
    _pump(app)
    assert idle == [], "idle after a shutdown"
    assert commits == [True]
  finally:
    shutil.rmtree(tmp)


def exercise_shutdown_waits_a_bounded_time_for_a_commit_in_progress():
  app = _app()
  tmp = tempfile.mkdtemp()
  inside, go_on = threading.Event(), threading.Event()
  real_replace = storage_module._atomic_replace

  def held(tmp_path, path):
    if threading.current_thread() is not threading.main_thread() \
       and str(path).endswith("messages.json"):
      inside.set()
      assert go_on.wait(30)
    return real_replace(tmp_path, path)

  storage_module._atomic_replace = held
  try:
    runner, session = _runner([_ANSWER], tmp)
    runner.start_turn(_user())
    assert inside.wait(10)                     # the worker is in the commit
    turn = runner.turn
    assert turn.state == CLOSED
    started = time.monotonic()
    runner.shutdown(timeout_ms=300)
    assert time.monotonic() - started < 5.0, "shutdown waited for the replace"
    assert turn.outcome.kind == KIND_FINISHED, "a frozen outcome was replaced"
    assert turn.outcome.driver_cancel == "close"
    go_on.set()
    assert turn.wait_settled(10) and turn.settle_result == COMMITTED
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "answer")]
    _pump(app)
  finally:
    go_on.set()
    storage_module._atomic_replace = real_replace
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_the_deadline_of_a_shutdown_counts_from_the_call():
  """The deadline is for all of ``shutdown``. What the wait for the worker has
  used up is not there for the commit, and the wait for the worker is no
  longer than the deadline is."""
  from qttbx.widgets.chat.agent import runner as runner_module
  app = _app()
  real_time, real_replace = runner_module.time, storage_module._atomic_replace
  for late in (True, False):
    tmp = tempfile.mkdtemp()
    gate, go_on = _Gate(), threading.Event()
    clock = SimpleNamespace(offset=0.0)
    clock.monotonic = lambda: time.monotonic() + clock.offset

    def held(tmp_path, path):
      assert go_on.wait(30)
      return real_replace(tmp_path, path)

    def let_go():
      go_on.set()
      gate.release.set()

    # It lets a shutdown that waits too long come back, and the test fails.
    watchdog = threading.Timer(10, let_go)
    watchdog.daemon = True
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn = runner.turn
      abandon = turn.abandon

      def abandon_late(reason):
        clock.offset = 60.0                    # the wait before took so long
        return abandon(reason)

      if late:
        turn.abandon = abandon_late
      storage_module._atomic_replace = held
      runner_module.time = clock
      watchdog.start()
      if late:
        runner.shutdown(timeout_ms=100, deadline_ms=30000)
      else:
        runner.shutdown(timeout_ms=30000, deadline_ms=300)
      assert not go_on.is_set(), (late, "shutdown outlasted its deadline")
      assert turn.outcome.kind == KIND_ABANDONED and turn.state == CLOSED, (
        late, turn.outcome, turn.state)
      go_on.set()
      assert turn.wait_settled(10) and turn.settle_result == COMMITTED, late
    finally:
      watchdog.cancel()
      let_go()
      runner_module.time = real_time
      storage_module._atomic_replace = real_replace
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_shutdown_abandons_a_worker_that_does_not_return():
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()
  try:
    runner, session = _runner(
      [[TextDelta(text="partial"), gate, TextDelta(text=" late")] + _ANSWER],
      tmp)                                     # it ignores every cancel
    late = []
    runner.text_delta.connect(late.append)
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    _pump(app)
    assert late == ["partial"]
    turn = runner.turn
    runner.cancel()
    started = time.monotonic()
    runner.shutdown(timeout_ms=300)
    assert time.monotonic() - started < 5.0, "teardown was not bounded"
    assert turn.outcome.kind == KIND_ABANDONED and turn.outcome.error == "close"
    assert turn.outcome.driver_cancel == "stop", "the first reason is kept"
    assert turn.wait_settled(5) and turn.settle_result == COMMITTED
    saved = session.storage.load(session.conv.meta.id)
    assert _texts(saved) == [("user", "hi"), ("assistant", "partial")]
    assert saved.messages[-1].stop_reason == "cancelled"
    assert not turn.drained and not slot_for(session.agent).ready()
    # The window goes on processing events while the worker is still away:
    # its thread must outlive that (destroying a running QThread aborts).
    _spin()
    # The worker comes back and finds its turn closed.
    gate.release.set()
    assert turn.wait_drained(10)
    _pump(app)
    assert late == ["partial"], "a late event reached the window"
    assert _texts(session.storage.load(session.conv.meta.id)) == [
      ("user", "hi"), ("assistant", "partial")]
    assert not slot_for(session.agent).ready(), "abandoned: never ready again"
  finally:
    gate.release.set()
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_shutdown_does_not_wait_for_the_commit_of_an_abandoned_turn():
  """The commit of an abandoned turn is not made on the calling thread: with
  the replace stalled, ``shutdown`` still returns within its bound."""
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()
  inside, go_on = threading.Event(), threading.Event()
  real_replace = storage_module._atomic_replace

  def held(tmp_path, path):
    inside.set()
    assert go_on.wait(30)
    return real_replace(tmp_path, path)

  try:
    runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                              tmp)
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    turn = runner.turn
    storage_module._atomic_replace = held
    started = time.monotonic()
    runner.shutdown(timeout_ms=300)
    assert time.monotonic() - started < 5.0, "shutdown waited for the replace"
    assert inside.wait(10), "the commit was not started"
    assert turn.outcome.kind == KIND_ABANDONED and turn.state == CLOSED
    go_on.set()
    assert turn.wait_settled(10) and turn.settle_result == COMMITTED
  finally:
    go_on.set()
    gate.release.set()
    storage_module._atomic_replace = real_replace
    if "turn" in locals():
      turn.wait_drained(10)
    shutil.rmtree(tmp, ignore_errors=True)


def _about(conv, text):
  """The lines of ``text`` that name ``conv``."""
  return [line for line in text.splitlines() if conv.meta.id in line]


def exercise_a_failed_commit_of_a_turn_given_up_on_is_said():
  """Nobody reads the result of a turn that ``shutdown`` gave up on: no
  ``idle`` follows. If its commit fails, the session log and stderr say so,
  each in one line that names the conversation and gives the error: also when
  the commit fails only after ``shutdown`` has returned, and when the worker
  comes back just then and is the one that makes it. It is said once only,
  whenever the worker returns. A commit that succeeds is not mentioned."""
  app = _app()
  real_replace = storage_module._atomic_replace
  for when in ("within the bound", "after it", "on the worker", "never"):
    tmp = tempfile.mkdtemp()
    gate = _Gate()
    inside, go_on = threading.Event(), threading.Event()

    def failing(tmp_path, path):
      inside.set()
      assert go_on.wait(30)
      if when == "never":
        return real_replace(tmp_path, path)
      raise OSError("no space\nleft")

    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      session.log = io.StringIO()
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn = runner.turn
      storage_module._atomic_replace = failing
      if when == "on the worker":
        abandon = turn.abandon

        def abandon_and_come_back(reason):
          abandon(reason)
          gate.release.set()
          assert turn.wait_settled(10), "the worker did not settle the turn"

        turn.abandon = abandon_and_come_back
      with contextlib.redirect_stderr(io.StringIO()) as stderr:
        if when != "after it":
          go_on.set()
        # What fails within the bound has been said when shutdown returns.
        runner.shutdown(timeout_ms=(2000 if when == "within the bound"
                                    else 300))
        assert turn.outcome.kind == KIND_ABANDONED
        if when == "after it":
          assert inside.wait(10), "the commit was not started"
          assert turn.state == CLOSED, turn.state
          assert stderr.getvalue() == "", stderr.getvalue()
          assert [t.daemon for t in threading.enumerate()
                  if t.name == "chat-settle"] == [True], threading.enumerate()
          go_on.set()
        if when != "within the bound":
          for thread in threading.enumerate():
            if thread.name == "chat-settle":
              thread.join(10)
        assert turn.state == SETTLED, (when, turn.state)
        assert turn.settle_result == (
          COMMITTED if when == "never" else FAILED), (when, turn.settle_result)
        storage_module._atomic_replace = real_replace
        gate.release.set()                     # the worker comes back
        assert turn.wait_drained(10)
        _pump(app)
      for name, text in (("session log", session.log.getvalue()),
                         ("stderr", stderr.getvalue())):
        said = text.splitlines()
        if when == "never":
          assert said == [], (when, name, said)
        else:
          assert len(said) == 1, (when, name, said)
          assert _about(session.conv, text) == said, (when, name, said)
          assert "no space left" in said[0], (when, name, said)
    finally:
      go_on.set()
      gate.release.set()
      storage_module._atomic_replace = real_replace
      if "turn" in locals():
        turn.wait_drained(10)
      shutil.rmtree(tmp, ignore_errors=True)


class _Unwritable(io.StringIO):
  """A log on a disk that is full, or one that was closed."""

  def write(self, text):
    raise OSError(errno.ENOSPC, "No space left on device")


def exercise_a_worker_that_fails_after_it_was_abandoned_reports_nothing():
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()
  try:
    runner, session = _runner(
      [[TextDelta(text="partial"), gate, RuntimeError("late failure")]], tmp)
    errors = []
    runner.error.connect(lambda message, recoverable, kind: errors.append(message))
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    turn = runner.turn
    runner.shutdown(timeout_ms=300)
    assert turn.outcome.kind == KIND_ABANDONED
    gate.release.set()
    assert turn.wait_drained(10)
    _pump(app)
    assert errors == [], errors
    # A control: the same failure in a turn nobody gave up on is reported.
    runner2, session2 = _runner(
      [[TextDelta(text="partial"), RuntimeError("failure")]], tmp)
    errors2, idle = [], []
    runner2.error.connect(lambda message, recoverable, kind: errors2.append(message))
    runner2.idle.connect(lambda: idle.append(1))
    runner2.start_turn(_user())
    assert _pump_until(app, lambda: idle)
    assert len(errors2) == 1 and "failure" in errors2[0], errors2
    assert runner2.turn.outcome.kind == "crashed"
    assert runner2.turn.settle_result == COMMITTED
  finally:
    gate.release.set()
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_whatever_leaves_run_turn_the_turn_is_settled():
  """A tool or a library that ends in ``sys.exit`` raises something that is
  not an ``Exception``. The worker settles its turn all the same and says that
  it has finished, so what had arrived is saved and the next turn can start,
  and the crash that is reported names what was raised."""
  app = _app()
  for exc in (SystemExit(3), KeyboardInterrupt(), RuntimeError("boom")):
    name = type(exc).__name__
    for before_the_turn in (False, True):
      case = (name, "before the turn" if before_the_turn else "in the turn")
      tmp = tempfile.mkdtemp()
      try:
        runner, session = _runner(
          [[TextDelta(text="partial"), exc], _ANSWER], tmp)
        run_turn = session.run_turn

        def leave(*args, **kwargs):
          raise exc

        if before_the_turn:
          session.run_turn = leave
        errors, idle = [], []
        runner.error.connect(
          lambda message, recoverable, kind: errors.append((message, kind)))
        runner.idle.connect(lambda: idle.append(1))
        assert runner.start_turn(_user())
        turn = runner.turn
        assert _pump_until(app, lambda: idle), (case, "no completion")
        assert turn.outcome.kind == KIND_CRASHED, (case, turn.outcome)
        assert turn.state == SETTLED, (case, turn.state, "never settled")
        assert turn.settle_result == (
          NOT_APPLICABLE if before_the_turn else COMMITTED), (
          case, turn.settle_result)
        assert len(errors) == 1 and "Worker crash" in errors[0][0], (
          case, errors)
        assert ("boom" if name == "RuntimeError" else name) in errors[0][0], (
          case, errors)
        assert turn.drained and runner.agent_ready(), (
          case, "the agent can never run another turn")
        session.run_turn = run_turn
        session.agent.scripts = [_ANSWER]
        session.agent.calls = 0
        assert runner.start_turn(_user("again")), case
        assert _pump_until(app, lambda: len(idle) == 2), case
        texts = _texts(session.storage.load(session.conv.meta.id))
        assert texts[-2:] == [("user", "again"), ("assistant", "answer")], (
          case, texts)
        assert (("assistant", "partial") in texts) != before_the_turn, (
          case, texts)
      finally:
        shutil.rmtree(tmp, ignore_errors=True)


def exercise_a_stop_after_the_worker_returned_is_a_veto():
  """Completion is queued; the user presses Stop before it is delivered.
  The outcome stands, the turn was settled once, and the cancel is kept for
  whoever decides what follows."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session = _runner([_ANSWER], tmp)
    idle = []
    runner.idle.connect(lambda: idle.append(1))
    runner.start_turn(_user())
    assert runner.wait_for_idle(5000)
    assert runner.is_busy(), "completion was delivered already"
    runner.cancel()
    turn = runner.turn
    assert turn.outcome.kind == KIND_FINISHED and turn.outcome.finish == CLEAN
    assert turn.outcome.driver_cancel == "stop"
    assert _pump_until(app, lambda: idle)
    assert turn.state == SETTLED and turn.settle_result == COMMITTED
    # A control with no cancel proceeds as usual.
    runner.start_turn(_user("again"))
    assert _pump_until(app, lambda: len(idle) == 2)
    assert runner.turn is not turn and runner.turn.outcome.driver_cancel == ""
  finally:
    shutil.rmtree(tmp)


def _asking(rounds, tmp):
  """A runner whose session asks before it runs ``echo``, for ``rounds`` turns.
  Returns it with its session and the lists of its cards, its ``idle`` signals
  and the tool's runs."""
  tool_round = [ToolUseRequested(id="t1", name="echo", input={}),
                TurnDone(stop_reason="tool_use", finish="tool_use")]
  runner, session = _runner([tool_round, _ANSWER] * rounds, tmp, policy="ask")
  cards, idle, ran = [], [], []
  session.tools.register_builtin(
    spec=ToolSpec(name="echo", description="d",
                  input_schema={"type": "object"}),
    handler=lambda name, input, cancel, session, tool_use_id: (
      ran.append(1) or "ok"),
    risk="write")
  runner.tool_use_requested.connect(
    lambda ev: cards.append(ev) if isinstance(ev, ToolApprovalRequest)
    else None)
  runner.idle.connect(lambda: idle.append(1))
  return runner, session, cards, idle, ran


def exercise_a_click_after_the_turn_ended_is_dropped_by_the_turn():
  """The runner hands the click on whether or not it is busy; the turn that
  asked is over, so nothing is recorded and nothing resolved."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle, ran = _asking(1, tmp)
    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    runner.submit_approval(ToolApprovalResponse(
      request_id=cards[0].request_id, decision="deny"))
    assert _pump_until(app, lambda: idle)
    assert not runner.is_busy() and runner.turn.state == SETTLED
    seen = []
    real_record = session.record_approval_remember
    real_submit = session.approvals.submit

    def record(response):
      seen.append("record")
      real_record(response)

    def submit(response):
      seen.append(("submit", real_submit(response)))
      return seen[-1][1]

    session.record_approval_remember = record
    session.approvals.submit = submit
    session.agent.submit_approval = lambda response: seen.append("agent")
    runner.submit_approval(ToolApprovalResponse(
      request_id=cards[0].request_id, decision="approve", remember="tool"))
    assert seen == ["record", ("submit", False)], seen
    assert session.policy.resolve("echo") == "ask", "a standing approval"
    assert ran == []
  finally:
    shutil.rmtree(tmp)


def exercise_only_the_turn_in_flights_own_card_can_stop_it():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle, ran = _asking(2, tmp)
    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    runner.submit_approval(ToolApprovalResponse(
      request_id=cards[0].request_id, decision="deny"))
    assert _pump_until(app, lambda: idle)
    runner.start_turn(_user("again"))
    assert _pump_until(app, lambda: len(cards) == 2)
    turn = runner.turn
    runner.submit_approval(ToolApprovalResponse(
      request_id=cards[0].request_id, decision="deny_and_stop"))
    assert turn.state == RUNNING and not turn.cancel.is_set(), \
      "a stop on an earlier turn's card cancelled the turn in flight"
    assert session.approvals.owns(cards[1].request_id)
    runner.submit_approval(ToolApprovalResponse(
      request_id=cards[1].request_id, decision="deny_and_stop"))
    assert _pump_until(app, lambda: len(idle) == 2)
    assert turn.outcome.kind == KIND_CANCELLED, turn.outcome
    assert turn.outcome.driver_cancel == "deny_and_stop", turn.outcome
    assert ran == []
  finally:
    shutil.rmtree(tmp)


def exercise_stop_at_a_card_wakes_the_worker_through_the_turn():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle, ran = _asking(1, tmp)
    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    runner.cancel()
    woke = _pump_until(app, lambda: idle)
    if not woke:
      runner.turn.abandon("close")           # let the thread go before failing
      _pump_until(app, lambda: idle)
    assert woke, "the worker was still waiting on the card"
    assert runner.turn.outcome.kind == KIND_CANCELLED
    assert runner.turn.outcome.driver_cancel == "stop" and ran == []
  finally:
    shutil.rmtree(tmp)


def exercise_the_turns_token_is_the_only_one():
  """The runner keeps no cancel token of its own, before a turn or in one. A
  Stop is seen on the token of the turn."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle, ran = _asking(1, tmp)
    assert not hasattr(runner, "_cancel")
    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    assert not hasattr(runner, "_cancel")
    token = runner.turn.cancel
    assert token is session.cancel and token.is_set() is False
    runner.cancel()
    assert token.is_set()
    assert _pump_until(app, lambda: idle)
  finally:
    shutil.rmtree(tmp)


def _questioning(scripts, tmp):
  """A runner whose model asks the user a question. Returns it with its
  session and the lists of its question cards and its ``idle`` signals."""
  runner, session = _runner(scripts, tmp)
  register_ask_user_question(session.tools)
  cards, idle = [], []
  runner.ask_user_question_requested.connect(cards.append)
  runner.idle.connect(lambda: idle.append(1))
  return runner, session, cards, idle


_QUESTION_ROUND = [
  ToolUseRequested(id="q1", name="phenix_ask_user_question", input={
    "questions": [{"question": "Q",
                   "options": [{"label": "A"}, {"label": "B"}]}]}),
  TurnDone(stop_reason="tool_use", finish="tool_use")]


def _results(conv):
  return [b.data["content"][0].data["text"] for m in conv.messages
          for b in m.content if b.type == "tool_result"]


def exercise_a_turns_events_go_to_its_own_worker_not_the_sessions_sink():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session = _runner([_ANSWER, _ANSWER], tmp)
    elsewhere, texts, idle = [], [], []
    sink = elsewhere.append
    session.on_event = sink
    runner.text_delta.connect(texts.append)
    runner.idle.connect(lambda: idle.append(1))
    for n in (1, 2):
      assert runner.start_turn(_user()) is True
      assert _pump_until(app, lambda: len(idle) == n)
      assert session.on_event is sink, "the runner took the session's sink"
      assert texts == ["answer"] * n, texts
    assert elsewhere == [], elsewhere
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_an_event_of_a_closed_turn_reaches_no_signal():
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()
  try:
    runner, session = _runner(
      [_ANSWER, [TextDelta(text="two"), gate, TextDelta(text=" more")]
       + _ANSWER[1:]], tmp)
    texts, idle = [], []
    runner.text_delta.connect(texts.append)
    runner.idle.connect(lambda: idle.append(1))
    runner.start_turn(_user())
    assert _pump_until(app, lambda: idle)
    old = runner.turn
    assert old.emit(TextDelta(text="late")) is False
    _pump(app)
    assert texts == ["answer"], texts
    runner.start_turn(_user("again"))
    assert gate.reached.wait(10)
    assert runner.turn is not old
    assert old.emit(TextDelta(text="late")) is False
    gate.release.set()
    assert _pump_until(app, lambda: len(idle) == 2)
    assert texts == ["answer", "two", " more"], texts
  finally:
    gate.release.set()
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_stop_at_a_question_wakes_the_worker_through_the_turn():
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle = _questioning([_QUESTION_ROUND, _ANSWER], tmp)
    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    runner.cancel()
    woke = _pump_until(app, lambda: idle)
    if not woke:
      runner.turn.abandon("close")           # let the thread go before failing
      _pump_until(app, lambda: idle)
    assert woke, "the worker was still waiting on the question"
    out = runner.turn.outcome
    assert out.kind == KIND_CANCELLED and out.driver_cancel == "stop", out
    assert _results(session.conv) == ["Cancelled during execution"]
    assert session.agent.calls == 1
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_an_answer_during_teardown_does_not_reach_the_next_question():
  """The worker has returned; a click on its question arrives before its
  completion is processed, and once more after that."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle = _questioning(
      [_QUESTION_ROUND, _ANSWER] * 2, tmp)

    def late():
      assert runner.submit_question_answer(
        cards[0].request_id, {"Q": "late"}) is False

    runner.start_turn(_user())
    assert _pump_until(app, lambda: cards)
    assert runner.submit_question_answer(cards[0].request_id, {"Q": "A"})
    assert runner.wait_for_idle(5000)
    assert runner.is_busy() and idle == [], "completion was delivered already"
    late()
    assert _pump_until(app, lambda: idle)
    late()
    runner.start_turn(_user("again"))
    assert _pump_until(app, lambda: len(cards) == 2)
    assert runner.turn.owns_interaction(cards[1].request_id), \
      "the question did not wait for its answer"
    assert runner.submit_question_answer(cards[1].request_id, {"Q": "B"})
    assert _pump_until(app, lambda: len(idle) == 2)
    assert [json.loads(r) for r in _results(session.conv)] == [
      {"Q": "A"}, {"Q": "B"}], _results(session.conv)
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_a_cancel_with_no_worker_running_touches_only_the_finished_turn():
  """Until the outcome of the finished turn is taken the cancel is kept on it
  as a veto; after that it changes nothing. Either way the next turn runs."""
  app = _app()
  tmp = tempfile.mkdtemp()
  try:
    runner, session, cards, idle = _questioning(
      [_ANSWER, _ANSWER, _QUESTION_ROUND, _ANSWER], tmp)
    runner.cancel()                          # no turn yet
    assert runner.turn is None
    runner.start_turn(_user())
    assert _pump_until(app, lambda: idle)
    assert not runner.is_busy()
    runner.cancel()
    first = runner.turn
    assert first.outcome.driver_cancel == "stop", "the veto was lost"
    assert first.outcome.kind == KIND_FINISHED and first.state == SETTLED
    assert not first.cancel.is_set()
    runner.start_turn(_user("two"))
    assert _pump_until(app, lambda: len(idle) == 2)
    second = runner.turn
    assert second.outcome.driver_cancel == "", second.outcome
    second.take_disposition()
    runner.cancel()
    assert second.outcome.driver_cancel == "", "changed after it was taken"
    runner.start_turn(_user("three"))
    assert _pump_until(app, lambda: cards)
    assert runner.turn.state == RUNNING
    assert runner.submit_question_answer(cards[0].request_id, {"Q": "A"})
    assert _pump_until(app, lambda: len(idle) == 3)
    out = runner.turn.outcome
    assert out.kind == KIND_FINISHED and out.driver_cancel == "", out
    assert [json.loads(r) for r in _results(session.conv)] == [{"Q": "A"}]
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


def exercise():
  exercise_the_worker_settles_before_it_reports_that_it_has_finished()
  exercise_a_turn_is_refused_while_the_agent_is_not_ready()
  exercise_stop_is_a_cancel_request_on_the_turn()
  exercise_deny_and_stop_goes_through_the_turn()
  exercise_shutdown_while_completion_is_queued_settles_nothing_again()
  exercise_shutdown_waits_a_bounded_time_for_a_commit_in_progress()
  exercise_the_deadline_of_a_shutdown_counts_from_the_call()
  exercise_shutdown_abandons_a_worker_that_does_not_return()
  exercise_shutdown_does_not_wait_for_the_commit_of_an_abandoned_turn()
  exercise_a_failed_commit_of_a_turn_given_up_on_is_said()
  exercise_a_worker_that_fails_after_it_was_abandoned_reports_nothing()
  exercise_whatever_leaves_run_turn_the_turn_is_settled()
  exercise_a_stop_after_the_worker_returned_is_a_veto()
  exercise_a_click_after_the_turn_ended_is_dropped_by_the_turn()
  exercise_only_the_turn_in_flights_own_card_can_stop_it()
  exercise_stop_at_a_card_wakes_the_worker_through_the_turn()
  exercise_the_turns_token_is_the_only_one()
  exercise_a_turns_events_go_to_its_own_worker_not_the_sessions_sink()
  exercise_an_event_of_a_closed_turn_reaches_no_signal()
  exercise_stop_at_a_question_wakes_the_worker_through_the_turn()
  exercise_an_answer_during_teardown_does_not_reach_the_next_question()
  exercise_a_cancel_with_no_worker_running_touches_only_the_finished_turn()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

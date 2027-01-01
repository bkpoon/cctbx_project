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
from qttbx.widgets.chat.agent import deadline as deadline_module
from qttbx.widgets.chat.agent.deadline import (
  ExitDeadline, stages_left_behind)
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
  CANCELLING, CLOSED, COMMITTED, FAILED, KIND_ABANDONED, KIND_CANCELLED,
  KIND_CRASHED, KIND_FINISHED, NOT_APPLICABLE, RUNNING, SETTLED, Turn,
  slot_for)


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


def exercise_the_runner_passes_on_why_it_cancels():
  """A bare ``cancel()`` is the Stop button. A caller with another reason
  gives it, and the turn's worker can read it before the turn is over."""
  app = _app()
  for reason, expected in (((), "stop"), (("close",), "close")):
    tmp = tempfile.mkdtemp()
    gate = _Gate()
    runner, _session = _runner(
      [[TextDelta(text="part"), gate, TextDelta(text="ial")] + _ANSWER],
      tmp, heeds_cancel=True)
    try:
      idle = []
      runner.idle.connect(lambda: idle.append(1))
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      runner.cancel(*reason)
      assert runner.turn.state == CANCELLING, runner.turn.state
      assert runner.turn.cancel_reason == expected, (
        reason, runner.turn.cancel_reason)
      gate.release.set()
      assert _pump_until(app, lambda: idle)
      assert runner.turn.outcome.driver_cancel == expected, (
        runner.turn.outcome)
    finally:
      gate.release.set()
      runner.shutdown()
      shutil.rmtree(tmp, ignore_errors=True)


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
  app = _app()
  real_time, real_replace = deadline_module.time, storage_module._atomic_replace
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
      deadline_module.time = clock
      watchdog.start()
      if late:
        runner.shutdown(timeout_ms=100, deadline=ExitDeadline(30))
      else:
        runner.shutdown(timeout_ms=30000, deadline=ExitDeadline(0.3))
      assert not go_on.is_set(), (late, "shutdown outlasted its deadline")
      assert turn.outcome.kind == KIND_ABANDONED and turn.state == CLOSED, (
        late, turn.outcome, turn.state)
      go_on.set()
      assert turn.wait_settled(10) and turn.settle_result == COMMITTED, late
    finally:
      watchdog.cancel()
      let_go()
      deadline_module.time = real_time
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


def _nothing_left_behind():
  """Wait for the threads of the stages that a shutdown left behind."""
  for thread in threading.enumerate():
    if thread.name.startswith("chat-exit"):
      thread.join(10)
  assert stages_left_behind() == [], stages_left_behind()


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
          assert stages_left_behind() == ["saving the turn"], (
            stages_left_behind())
          go_on.set()
        if when != "within the bound":
          _nothing_left_behind()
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


def exercise_a_commit_that_is_cut_short_is_said():
  """What cuts it short is no failure of the save, and nobody else hears of it:
  the commit is made on a thread of its own. ``shutdown`` ends as usual."""
  app = _app()
  tmp = tempfile.mkdtemp()
  gate = _Gate()

  def cut_short():
    raise SystemExit(3)

  try:
    runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                              tmp)
    session.log = io.StringIO()
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    turn = runner.turn
    settle, turn.settle = turn.settle, cut_short
    with contextlib.redirect_stderr(io.StringIO()) as stderr:
      runner.shutdown(timeout_ms=100)
    for text in (session.log.getvalue(), stderr.getvalue()):
      said = _about(session.conv, text)
      assert len(said) == 1 and "SystemExit(3)" in said[0], text
    turn.settle = settle
    assert not runner.is_busy() and stages_left_behind() == []
  finally:
    gate.release.set()
    if "turn" in locals():
      turn.wait_drained(10)
    _pump(app)
    shutil.rmtree(tmp, ignore_errors=True)


class _Unwritable(io.StringIO):
  """A log on a disk that is full, or one that was closed."""

  def write(self, text):
    raise OSError(errno.ENOSPC, "No space left on device")


def exercise_a_failed_commit_of_a_finished_turn_is_in_the_log():
  """The worker's own commit of a turn that has finished. The owner of the
  turn's end shows on ``idle`` that it failed, and for some seconds only, so
  the session log has it as well, with the reason: the error of a file that
  could not be written, or why storage refused the save. A commit that succeeds
  leaves no line. A log that cannot be written keeps nothing from its end."""
  app = _app()
  real_replace = storage_module._atomic_replace

  def failing(tmp_path, path):
    raise OSError("the turn's own error")

  for what in ("fails", "is refused", "succeeds", "fails, and so does the log"):
    tmp = tempfile.mkdtemp()
    try:
      runner, session = _runner([_ANSWER], tmp)
      session.log = _Unwritable() if "the log" in what else io.StringIO()
      idle = []
      runner.idle.connect(lambda: idle.append(1))
      if what == "is refused":
        session.storage.clear_conversation_lock(session.conv.meta.id)
        (session.storage.conv_dir(session.conv.meta.id) / ".open").write_text(
          "1@some-other-host\n", encoding="utf-8")
      elif what != "succeeds":
        storage_module._atomic_replace = failing
      with contextlib.redirect_stderr(io.StringIO()) as stderr:
        assert runner.start_turn(_user())
        assert _pump_until(app, lambda: idle), (what, "no completion")
      turn = runner.turn
      assert turn.outcome.kind == KIND_FINISHED, (what, turn.outcome)
      assert turn.settle_result == (
        COMMITTED if what == "succeeds" else FAILED), (what, turn.settle_result)
      assert runner.agent_ready() and stderr.getvalue() == "", (
        what, stderr.getvalue())
      said = [line for line in session.log.getvalue().splitlines()
              if "save failed" in line]
      if what in ("fails", "is refused"):
        assert len(said) == 1 and turn.settle_error in said[0], (what, said)
        assert ("the turn's own error" if what == "fails"
                else "open in another phenix.agent") in said[0], (what, said)
      else:
        assert session.log.getvalue() == "", (what, session.log.getvalue())
    finally:
      storage_module._atomic_replace = real_replace
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_one_stream_that_cannot_be_written_leaves_the_other():
  """What keeps the turn from being saved can keep the session log from being
  written as well: they are on the same disk. The failure is on stderr all the
  same, and in the log if it is stderr that is gone. ``shutdown`` says what it
  can and ends as usual, also for what it says on the thread that called."""
  app = _app()
  real_replace = storage_module._atomic_replace

  def failing(tmp_path, path):
    raise OSError("the turn's own error")

  def snapshot(cut_off):
    raise RuntimeError("the child would not close")

  for bad in ("the log", "stderr"):
    tmp = tempfile.mkdtemp()
    gate = _Gate()
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      log, stderr = io.StringIO(), io.StringIO()
      if bad == "the log":
        log = _Unwritable()
      else:
        stderr = _Unwritable()
      session.log = log
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn = runner.turn
      Turn(turn.conv_id, parent=turn).bind(snapshot=snapshot)
      storage_module._atomic_replace = failing
      with contextlib.redirect_stderr(stderr):
        try:
          runner.shutdown(timeout_ms=300)
        except Exception as e:
          raise AssertionError("shutdown raised %r" % e)
        _nothing_left_behind()
      assert turn.settle_result == FAILED and not runner.is_busy(), bad
      good = stderr if bad == "the log" else log
      said = _about(session.conv, good.getvalue())
      assert len(said) == 2, (bad, good.getvalue())
      assert "the child would not close" in said[0], (bad, said)
      assert "the turn's own error" in said[1], (bad, said)
    finally:
      gate.release.set()
      storage_module._atomic_replace = real_replace
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_shutdown_settles_a_turn_whose_child_fails_to_close():
  """Closing the turn closes its children. Whatever that raises, what had
  arrived of the turn is saved, the runner is down when ``shutdown`` returns,
  and the error is said as a failed commit is."""
  app = _app()
  for exc in (RuntimeError("the child would not close"), KeyboardInterrupt()):
    tmp = tempfile.mkdtemp()
    gate = _Gate()
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      session.log = io.StringIO()
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn = runner.turn

      def snapshot(cut_off):
        raise exc

      Turn(turn.conv_id, parent=turn).bind(snapshot=snapshot)
      with contextlib.redirect_stderr(io.StringIO()) as stderr:
        try:
          # However long the save takes, it is waited for.
          runner.shutdown(timeout_ms=300, deadline=ExitDeadline(30))
        except BaseException as e:
          raise AssertionError("shutdown raised %r" % e)
      assert turn.outcome.kind == KIND_ABANDONED, turn.outcome
      assert turn.state == SETTLED and turn.settle_result == COMMITTED, (
        repr(exc), turn.state, turn.settle_error)
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"), ("assistant", "partial")]
      assert runner.is_busy() is False
      for text in (session.log.getvalue(), stderr.getvalue()):
        said = _about(session.conv, text)
        assert len(said) == 1 and text.splitlines() == said, (repr(exc), text)
        assert (str(exc) or "KeyboardInterrupt") in said[0], said
      _spin()                                  # its thread outlives this
    finally:
      gate.release.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


class _Interrupted(ExitDeadline):
  """A deadline in whose waits a Ctrl-C arrives: in those that ``cut`` names,
  as they begin. They are, in this order, for the ``worker``, for the ``commit``
  and for the ``thread``, which is waited for once the worker has made the
  commit. No signal is sent. ``made`` has the waits there were, and ``raised``
  the interrupts. ``begins(wait)`` is called as one begins."""

  _ORDER = ("worker", "commit", "thread")

  def __init__(self, cut, begins=lambda wait: None):
    super().__init__(60)
    self.cut, self.begins, self.made, self.raised = cut, begins, [], []

  def wait(self, come, seconds=None, **kwargs):
    self.made.append(self._ORDER[len(self.made)])
    self.begins(self.made[-1])
    if self.made[-1] in self.cut:
      self.raised.append(KeyboardInterrupt())
      raise self.raised[-1]
    return super().wait(come, seconds, **kwargs)


def _interrupted_shutdown(runner, deadline, timeout_ms):
  """Shut ``runner`` down and check that the last interrupt comes out at the
  end: the runner is down by then, and a second ``shutdown`` does nothing."""
  thread, turn = runner._thread, runner.turn
  try:
    runner.shutdown(timeout_ms=timeout_ms, deadline=deadline)
  except KeyboardInterrupt as e:
    assert e is deadline.raised[-1], "another interrupt than the last"
  else:
    raise AssertionError("the interrupt was lost")
  assert runner.is_busy() is False and runner._thread is None
  outcome, reasons, made = turn.outcome, turn.cancel_reasons, deadline.made[:]
  runner.shutdown(timeout_ms=timeout_ms, deadline=deadline)
  assert turn.outcome is outcome and turn.cancel_reasons == reasons
  assert deadline.made == made, "a second shutdown waited"
  return thread, turn


def exercise_an_interrupt_while_shutdown_waits_gives_the_turn_up():
  """A Ctrl-C in the terminal, while the window waits for a worker that does
  not return, or for the commit of its turn, or in both waits. It ends the
  wait it arrives in, as if that had run out. The turn is given up on and
  saved, the runner is down, and only then is the interrupt raised."""
  from qttbx.widgets.chat.agent import runner as runner_module
  app = _app()
  for where in (("worker",), ("commit",), ("worker", "commit")):
    tmp = tempfile.mkdtemp()
    gate = _Gate()
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      wait = runner._thread.wait
      deadline = _Interrupted(where)
      thread, turn = _interrupted_shutdown(
        runner, deadline, 5000 if "worker" in where else 100)
      assert deadline.made == ["worker", "commit"], (where, deadline.made)
      assert len(deadline.raised) == len(where), (where, deadline.raised)
      assert turn.outcome.kind == KIND_ABANDONED, (where, turn.outcome)
      assert turn.outcome.error == "close", (where, turn.outcome)
      assert turn.wait_settled(10) and turn.settle_result == COMMITTED, (
        where, turn.state, turn.settle_error)
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"), ("assistant", "partial")], where
      # The thread is kept for as long as its worker is away, and ends then.
      assert thread in [t for t, _worker in runner_module._left_running], where
      gate.release.set()
      assert turn.wait_drained(10) and wait(10000), (where, "still running")
      assert _pump_until(app, lambda: thread not in [
        t for t, _worker in runner_module._left_running]), where
    finally:
      gate.release.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_an_interrupt_while_the_worker_commits_leaves_the_turn_its_end():
  """The worker has closed its turn and is in the commit. A Ctrl-C while
  ``shutdown`` waits for it, or for its thread once the commit is made, takes
  nothing from the turn: it ended as it did, and it is saved. The one that
  comes first leaves ``shutdown`` the wait for the thread, which is down when
  the interrupt is raised."""
  from qttbx.widgets.chat.agent import runner as runner_module
  app = _app()
  real_replace = storage_module._atomic_replace
  for where in ("worker", "thread"):
    tmp = tempfile.mkdtemp()
    inside, go_on = threading.Event(), threading.Event()

    def held(tmp_path, path):
      inside.set()
      assert go_on.wait(30)
      return real_replace(tmp_path, path)

    def begins(wait):
      if wait == "commit":
        go_on.set()                            # the commit goes on only now

    try:
      runner, session = _runner([_ANSWER], tmp)
      storage_module._atomic_replace = held
      runner.start_turn(_user())
      assert inside.wait(10)
      deadline = _Interrupted((where,), begins)
      thread, turn = _interrupted_shutdown(
        runner, deadline, 5000 if where == "worker" else 100)
      assert deadline.made == ["worker", "commit", "thread"], (
        where, deadline.made, "its thread was not waited for")
      if where == "worker":
        assert thread not in [
          t for t, _worker in runner_module._left_running], "still running"
      assert turn.outcome.kind == KIND_FINISHED, (where, turn.outcome)
      assert turn.outcome.driver_cancel == "close", (where, turn.outcome)
      assert turn.state == SETTLED and turn.settle_result == COMMITTED, (
        where, turn.state, turn.settle_error)
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"), ("assistant", "answer")], where
      assert turn.wait_drained(10), where
      _pump(app)
    finally:
      go_on.set()
      storage_module._atomic_replace = real_replace
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_an_interrupt_as_the_turn_is_given_up_on_does_not_lose_it():
  """A Ctrl-C arrives as ``shutdown`` closes the turn of a worker that does not
  return, before that has done anything. It is closed all the same, by a second
  try, and saved. Nothing failed, so nothing is said, and the interrupt is
  raised at the end, as one that arrives in a wait. If the second try is cut
  short as well, there is no more to be done for the turn: that is said, and the
  runner is down."""
  app = _app()
  for times in (1, 2):
    tmp = tempfile.mkdtemp()
    gate, tries = _Gate(), []
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      session.log = io.StringIO()
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn, raised = runner.turn, []
      abandon = turn.abandon

      def cut(reason):
        tries.append(turn.state)
        if len(tries) <= times:
          raise KeyboardInterrupt
        return abandon(reason)

      turn.abandon = cut
      with contextlib.redirect_stderr(io.StringIO()) as stderr:
        try:
          runner.shutdown(timeout_ms=100, deadline=ExitDeadline(30))
        except BaseException as exc:
          raised.append(type(exc))
      assert raised == [KeyboardInterrupt], (times, raised)
      assert tries == [RUNNING, RUNNING], (times, tries)
      assert not runner.is_busy() and runner._thread is None, times
      said = _about(session.conv, stderr.getvalue())
      assert said == _about(session.conv, session.log.getvalue()), times
      if times == 1:
        assert said == [], said
        assert turn.outcome.kind == KIND_ABANDONED, turn.outcome
        assert turn.settle_result == COMMITTED, turn.settle_error
        assert _texts(session.storage.load(session.conv.meta.id)) == [
          ("user", "hi"), ("assistant", "partial")]
      else:
        assert len(said) == 2 and "closing the last turn failed" in said[0], (
          said)
        assert "the last turn was not saved" in said[1], said
        assert turn.outcome is None and stages_left_behind() == [], (
          turn.outcome, stages_left_behind())
    finally:
      gate.release.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _still_clock():
  """The clock that a deadline goes by stands still, at zero, but for what the
  test adds to the list that this yields."""
  passed, real = [0.0], deadline_module.time
  deadline_module.time = SimpleNamespace(monotonic=lambda: sum(passed))
  try:
    yield passed
  finally:
    deadline_module.time = real


class _Noted(ExitDeadline):
  """A deadline that notes in ``waits`` the bound of each wait for the worker,
  in seconds: no other wait has one of its own."""

  def __init__(self, seconds):
    super().__init__(seconds)
    self.waits = []

  def wait(self, come, seconds=None, **kwargs):
    if seconds is not None:
      self.waits.append(seconds)
    return super().wait(come, seconds, **kwargs)


def exercise_a_shortened_deadline_ends_the_wait_for_the_worker():
  """The worker has an hour, and does not return. Somebody shortens the deadline
  while ``shutdown`` waits for it: that takes the time of the worker off, but
  for a second, and it is given up on when that is over. All that is left then
  is there for the rest. So it is if that was before ``shutdown`` has looked at
  the deadline, and after the caller has worked out the hour from it. No time
  passes here but what the test adds, in that second a quarter of it at a time,
  so nothing else can end a wait. If less than a second is left, the worker has
  no more than that. A deadline that is not shortened, and one that has less
  than that beyond the worker's time from the start, give the worker what it was
  to have, and no second: it is given up on at once then."""
  app = _app()
  for case, in_all, seconds, second, left_then in (
      ("shortened", 3605.0, 3600.0, 1.0, 4.0),
      ("shortened before", 3605.0, 3600.0, 1.0, 4.0),
      ("shortened to less", 3605.0, 3600.0, 0.5, 0.0),
      ("as it was", 3605.0, 3600.0, 0.0, 5.0),
      ("a short one", 3.0, 2.0, 0.0, 1.0)):
    tmp = tempfile.mkdtemp()
    gate, looks, left = _Gate(), [], []
    try:
      runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                                tmp)
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn, abandon = runner.turn, runner.turn.abandon
      with _still_clock() as passed:
        deadline = _Noted(in_all)
        if case == "shortened before":
          deadline.shorten()

        def between():
          if turn.state != RUNNING:
            return
          looks.append(len(deadline.waits))
          if len(looks) > 40:
            gate.release.set()                 # it waits on, and is let out
          elif looks[-1] == 2:
            passed.append(0.25)
          elif len(looks) == 3:
            if case == "shortened":
              deadline.shorten()
            elif case == "shortened to less":
              deadline.shorten(second)
            elif case != "shortened before":
              passed.append(seconds)

        def given_up_on(reason):
          left.append(deadline.left())
          return abandon(reason)

        turn.abandon, deadline.between = given_up_on, between
        runner.shutdown(timeout_ms=int(1000 * seconds), deadline=deadline)
      assert not gate.release.is_set(), (case, len(looks), "it waits on")
      assert looks.count(1) == (
        0 if case == "shortened before" else 3), (case, looks)
      assert deadline.waits == [seconds] + [1.0] * (second > 0), (
        case, deadline.waits)
      assert 0.25 * looks.count(2) == second, (case, looks)
      assert left == [left_then], (case, left)
      assert turn.outcome.kind == KIND_ABANDONED, (case, turn.outcome)
      assert turn.settle_result == COMMITTED, (case, turn.settle_error)
    finally:
      gate.release.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_a_late_worker_is_told_before_it_is_given_up_on():
  """The time of a worker is over. It is told to hurry, once. If it waits for
  the turn's sub-agents, that wait ends, and it has a second to end the turn by
  itself. If it waits for something else, it has had all of its time, and is
  given up on at once; but if somebody has shortened the deadline, as a Ctrl-C
  does, it has that second too. What it waits for may come then, or it gets to
  the wait for the sub-agents, which ends at once. If it ends the turn in the
  second the turn is not given up on, and if not it is. One that has returned,
  or that has closed its turn and is saving it, is told nothing."""
  app = _app()
  real_replace = storage_module._atomic_replace

  def between():
    # The time of the first wait is over. In the next one the test lets the
    # worker have what it waits for, or a second goes by.
    looks.append(len(deadline.waits))
    if looks == [1]:
      passed.append(deadline.waits[0])
    elif len(looks) > 200:
      gate.release.set()                       # it waits on, and is let out
    elif turn.state == CLOSED:
      go_on.set()
    elif looks.count(2) == 1:
      if not kept:
        passed.append(deadline.waits[1])
      elif answers == [False]:
        gate.release.set()

  def held(tmp_path, path):
    saving.set()
    assert go_on.wait(30)
    return real_replace(tmp_path, path)

  def waits_for_a_sub_agent():
    hook = runner.turn.on_hurry(heard.set)
    gate.reached.set()
    assert heard.wait(30), "it was not told"
    hook.remove()

  # The answers of ``Turn.hurry``: whether a wait for the sub-agents was there.
  sub_agent = waits_for_a_sub_agent
  for case, shortened, busy, answers, second, kept in (
      ("it ends the turn", False, (sub_agent,), [True], True, True),
      ("it does not manage", False, (sub_agent, "gate"), [True], True, False),
      ("it waits for something else", False, ("gate",), [False], False, False),
      ("what it waits for comes", True, ("gate",), [False], True, True),
      ("that does not come", True, ("gate",), [False], True, False),
      ("it gets to that wait then", True, ("gate", sub_agent), [False], True,
       True),
      ("it saves the turn", False, (), [], False, True),
      ("it has returned", False, (), [], False, True)):
    tmp = tempfile.mkdtemp()
    gate, heard = _Gate(), threading.Event()
    calls, looks = [], []
    saving, go_on = threading.Event(), threading.Event()
    try:
      runner, session = _runner(
        [[TextDelta(text="partial")]
         + [gate if step == "gate" else step for step in busy] + _ANSWER], tmp)
      if case == "it saves the turn":
        storage_module._atomic_replace = held
      runner.start_turn(_user())
      turn = runner.turn
      if busy:
        assert gate.reached.wait(10), case
      elif case == "it saves the turn":
        assert saving.wait(10), case
      else:
        assert runner.wait_for_idle(10000), case
      hurry = turn.hurry

      def noted():
        calls.append(hurry())
        return calls[-1]

      turn.hurry = noted
      with _still_clock() as passed:
        deadline = _Noted(30)
        if shortened:
          deadline.shorten()
        deadline.between = between
        runner.shutdown(timeout_ms=100, deadline=deadline)
      assert len(looks) <= 200, (case, "it waits on")
      assert calls == answers, (case, calls)
      assert deadline.waits == [0.1] + [1.0] * second, (case, deadline.waits)
      assert turn.outcome.kind == (
        KIND_FINISHED if kept else KIND_ABANDONED), (case, turn.outcome)
      assert turn.outcome.driver_cancel == "close", (case, turn.outcome)
      assert turn.settle_result == COMMITTED, (case, turn.settle_error)
    finally:
      gate.release.set()
      heard.set()
      go_on.set()
      storage_module._atomic_replace = real_replace
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_a_worker_that_was_told_has_its_second_in_a_shortened_shutdown():
  """Somebody shortens the deadline, as a Ctrl-C does in the close of a window:
  before ``shutdown`` is called, or while that waits for the worker. The hour of
  the worker is off then. It is told to hurry, and has its second all the same,
  whether it waits for the turn's sub-agents or for something else: one that
  needs nine tenths of that to end the turn, to write its session on a slow disk
  for instance, is waited for, and the turn is not given up on. One that is not
  done when the second is over is. No time passes here but what the test
  adds."""
  app = _app()
  for when, needs, waits_for in (
      ("before", 0.9, "a sub-agent"), ("in the wait", 0.9, "a sub-agent"),
      ("before", 1.0, "a sub-agent"), ("before", 0.9, "something else"),
      ("in the wait", 0.9, "something else"),
      ("before", 1.0, "something else")):
    tmp, case = tempfile.mkdtemp(), (when, needs, waits_for)
    gate, heard, looks = _Gate(), threading.Event(), []

    def waits_for_a_sub_agent():
      hook = runner.turn.on_hurry(heard.set)
      gate.reached.set()
      assert heard.wait(30), "it was not told"
      hook.remove()
      gate()                                   # and has something left to do

    def between():
      if turn.state != RUNNING:
        return
      looks.append(len(deadline.waits))
      if looks[-1] == 1:
        deadline.shorten()
      elif looks.count(2) == 1:
        passed.append(needs)
      else:                                    # still inside its second
        gate.release.set()

    try:
      runner, session = _runner(
        [[TextDelta(text="partial"), waits_for_a_sub_agent
          if waits_for == "a sub-agent" else gate] + _ANSWER], tmp)
      runner.start_turn(_user())
      assert gate.reached.wait(10), case
      turn = runner.turn
      with _still_clock() as passed:
        deadline = _Noted(3605.0)
        if when == "before":
          deadline.shorten()
        deadline.between = between
        runner.shutdown(timeout_ms=3600000, deadline=deadline)
      in_time = needs < 1.0
      assert deadline.shortened, (case, "this shows nothing")
      assert heard.is_set() == (waits_for == "a sub-agent"), (
        case, deadline.waits, "it was not told")
      assert deadline.waits == [3600.0, 1.0], (case, deadline.waits)
      assert (1 in looks) == (when == "in the wait"), (case, looks)
      assert turn.outcome.kind == (
        KIND_FINISHED if in_time else KIND_ABANDONED), (
        case, turn.outcome, looks)
      assert gate.release.is_set() == in_time, (case, looks, "it waits on")
      assert turn.outcome.driver_cancel == "close", (case, turn.outcome)
      assert turn.settle_result == COMMITTED, (case, turn.settle_error)
      assert _texts(session.storage.load(session.conv.meta.id)) == [
        ("user", "hi"),
        ("assistant", "partialanswer" if in_time else "partial")], case
    finally:
      gate.release.set()
      heard.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_an_interrupt_as_a_late_worker_is_told_is_raised_at_the_end():
  """A Ctrl-C arrives as a late worker is told that its time is over, or in the
  second that it has then, or in the wait before. One that has cut the telling
  short leaves it no second, since it has not heard, also if the deadline was
  shortened. The turn is closed and saved in each case, and the runner is down,
  before the last interrupt is raised. A worker that was told and ends the turn
  by itself does not cost the caller the one that came first."""
  app = _app()
  for cut, shortened in (
      (("the wait",), False), (("the call",), False), (("the call",), True),
      (("the second",), False), (("the wait", "the call"), False),
      (("the wait", "the second"), False)):
    tmp = tempfile.mkdtemp()
    gate, heard, raised, waits = _Gate(), threading.Event(), [], []

    def interrupt(where):
      if where in cut:
        raised.append(KeyboardInterrupt())
        raise raised[-1]

    class Cut(ExitDeadline):
      def wait(self, come, seconds=None, **kwargs):
        if seconds is not None:                # those for the worker
          waits.append(seconds)
          interrupt("the wait" if len(waits) == 1 else "the second")
        return super().wait(come, seconds, **kwargs)

    def waits_for_a_sub_agent():
      hook = runner.turn.on_hurry(heard.set)
      gate.reached.set()
      assert heard.wait(30), "it was not told"
      hook.remove()
      if cut != ("the wait",):
        gate()                                 # and does not manage

    try:
      runner, session = _runner(
        [[TextDelta(text="partial"), waits_for_a_sub_agent] + _ANSWER], tmp)
      runner.start_turn(_user())
      assert gate.reached.wait(10), cut
      turn, hurry, out = runner.turn, runner.turn.hurry, []

      def call():
        interrupt("the call")
        return hurry()

      turn.hurry = call
      with _still_clock() as passed:
        deadline = Cut(30)
        if shortened:
          deadline.shorten()
        # Only the first wait is over by its time: 0.1 seconds. So would be the
        # second of a worker that has not heard.
        deadline.between = lambda: (
          len(waits) == 1 or "the call" in cut) and passed.append(0.1)
        try:
          runner.shutdown(timeout_ms=100, deadline=deadline)
        except BaseException as exc:
          out.append(exc)
      assert len(raised) == len(cut), (cut, raised, "this shows nothing")
      assert len(out) == 1 and out[0] is raised[-1], (cut, out, raised)
      assert waits == ([0.1] if "the call" in cut else [0.1, 1.0]), (cut, waits)
      assert runner._thread is None and not runner.is_busy(), cut
      assert turn.outcome.kind == (
        KIND_FINISHED if cut == ("the wait",) else KIND_ABANDONED), (
        cut, turn.outcome)
      assert turn.settle_result == COMMITTED, (cut, turn.settle_error)
      saved = _texts(session.storage.load(session.conv.meta.id))
      assert "".join(text for _role, text in saved) == (
        "hipartialanswer" if cut == ("the wait",) else "hipartial"), (
        cut, saved)
    finally:
      gate.release.set()
      heard.set()
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_shutdown_waits_in_short_steps():
  """Python raises an interrupt between two calls. A wait that Qt makes, or
  Windows, has to return first, so a long one is made of short ones, which add
  up to the time there is."""
  app = _app()
  tmp = tempfile.mkdtemp()
  gate, go_on = _Gate(), threading.Event()
  real_replace = storage_module._atomic_replace
  steps = []

  class Noted(ExitDeadline):
    def wait(self, come, seconds=None, **kwargs):
      steps.append([])

      def noted(seconds):
        steps[-1].append(seconds)
        return come(seconds)

      return super().wait(noted, seconds, **kwargs)

  def held(tmp_path, path):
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
    runner.shutdown(timeout_ms=600, deadline=Noted(1.2))
    took = time.monotonic() - started
    assert turn.outcome.kind == KIND_ABANDONED and turn.state == CLOSED
    assert took > 1.19, "it gave up after %.3f of 1.2 s" % took
    assert len(steps) == 2, "one for the worker and one for the commit"
    for made in steps:
      assert len(made) > 1 and max(made) <= 0.25, made
  finally:
    go_on.set()
    gate.release.set()
    storage_module._atomic_replace = real_replace
    if "turn" in locals():
      turn.wait_drained(10)
    _pump(app)
    shutil.rmtree(tmp, ignore_errors=True)


def exercise_nothing_that_is_queued_reaches_a_runner_that_goes_down():
  """The caller of ``shutdown`` can process events in its waits. What the worker
  had sent is delivered then, or later: its events, and that it has finished.
  The runner takes none of it. The signals it gives stay silent, ``idle``
  included, and its thread is the shutdown's to take down: the slot for the
  completion would wait for it with no bound. Of a runner that is not shut down
  the same events come through, and of one that starts a turn after that."""
  app = _app()
  real_replace = storage_module._atomic_replace
  for which in ("the worker returns", "it stays away", "no shutdown"):
    tmp = tempfile.mkdtemp()
    gate, go_on, leave = _Gate(), threading.Event(), threading.Event()
    heard, delivered = [], []

    def slow_to_leave(done):
      # The worker has said that it has finished, and has not returned.
      leave.wait(20)                           # not for good, if this fails
      done.set()

    def held(tmp_path, path):
      assert go_on.wait(30)
      return real_replace(tmp_path, path)

    try:
      runner, session = _runner(
        [[TextDelta(text="partial"), gate] + _ANSWER, _ANSWER], tmp)
      runner.text_delta.connect(lambda text: heard.append(text))
      runner.turn_done.connect(lambda ev: heard.append("done"))
      runner.idle.connect(lambda: heard.append("idle"))
      for name in ("_dispatch_event", "_on_worker_finished"):
        # Connected as the turn starts, so that what is delivered is seen.
        real = getattr(runner, name)
        setattr(runner, name, lambda *a, real=real, name=name: (
          delivered.append(name), real(*a)))
      runner.start_turn(_user())
      assert gate.reached.wait(10)
      turn, thread = runner.turn, runner._thread
      if which == "the worker returns":
        done = runner._worker_done
        runner._worker.done = SimpleNamespace(set=lambda: slow_to_leave(done))
      if which == "no shutdown":
        gate.release.set()
        assert _pump_until(app, lambda: "idle" in heard)
        assert heard == ["partial", "answer", "done", "idle"], heard
        continue
      storage_module._atomic_replace = held
      deadline = ExitDeadline(30)

      def between():
        app.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        assert runner._thread is thread, "taken down from under the shutdown"
        if which == "the worker returns":
          gate.release.set()
        if turn.state == CLOSED:
          go_on.set()
        if "_on_worker_finished" in delivered:
          leave.set()

      deadline.between = between
      runner.shutdown(
        timeout_ms=30000 if which == "the worker returns" else 100,
        deadline=deadline)
      assert "_dispatch_event" in delivered, (which, "this shows nothing")
      assert ("_on_worker_finished" in delivered) == (
        which == "the worker returns"), (which, delivered)
      assert turn.outcome.kind == (
        KIND_FINISHED if which == "the worker returns" else KIND_ABANDONED), (
        which, turn.outcome)
      assert turn.settle_result == COMMITTED, (which, turn.settle_error)
      gate.release.set()
      assert turn.wait_drained(10)
      _pump(app)
      assert heard == [], (which, heard)
      if which == "the worker returns":
        # The next turn is heard, if there is one.
        assert runner.start_turn(_user())
        assert _pump_until(app, lambda: "idle" in heard), heard
        assert heard == ["answer", "done", "idle"], heard
    finally:
      leave.set()
      go_on.set()
      gate.release.set()
      storage_module._atomic_replace = real_replace
      if "turn" in locals():
        turn.wait_drained(10)
      _pump(app)
      shutil.rmtree(tmp, ignore_errors=True)


def exercise_threads_that_qt_would_wait_for_are_counted():
  """A worker's that ``shutdown`` has left, for as long as it runs and also
  when no event is processed any more, and those of Qt's thread pool. Qt aborts
  the program for the first as it ends, and waits for the second."""
  from qttbx.widgets.chat.agent.runner import qt_threads_running
  app = _app()
  tmp = tempfile.mkdtemp()
  gate, scan = _Gate(), _Gate()

  class Scan(QtCore.QRunnable):
    def run(self):
      scan()

  pool = QtCore.QThreadPool.globalInstance()
  try:
    assert pool.waitForDone(10000) and qt_threads_running() == 0, (
      qt_threads_running())
    runner, session = _runner([[TextDelta(text="partial"), gate] + _ANSWER],
                              tmp)
    runner.start_turn(_user())
    assert gate.reached.wait(10)
    thread, turn = runner._thread, runner.turn
    runner.shutdown(timeout_ms=50)
    assert qt_threads_running() == 1, qt_threads_running()
    pool.start(Scan())
    assert scan.reached.wait(10)
    assert qt_threads_running() == 2, qt_threads_running()
    scan.release.set()
    assert pool.waitForDone(10000)
    assert qt_threads_running() == 1, qt_threads_running()
    gate.release.set()
    assert turn.wait_drained(10) and thread.wait(10000)
    assert qt_threads_running() == 0, qt_threads_running()
  finally:
    scan.release.set()
    gate.release.set()
    if "turn" in locals():
      turn.wait_drained(10)
    _pump(app)
    shutil.rmtree(tmp, ignore_errors=True)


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
  exercise_the_runner_passes_on_why_it_cancels()
  exercise_deny_and_stop_goes_through_the_turn()
  exercise_shutdown_while_completion_is_queued_settles_nothing_again()
  exercise_shutdown_waits_a_bounded_time_for_a_commit_in_progress()
  exercise_the_deadline_of_a_shutdown_counts_from_the_call()
  exercise_shutdown_abandons_a_worker_that_does_not_return()
  exercise_shutdown_does_not_wait_for_the_commit_of_an_abandoned_turn()
  exercise_a_failed_commit_of_a_turn_given_up_on_is_said()
  exercise_a_commit_that_is_cut_short_is_said()
  exercise_a_failed_commit_of_a_finished_turn_is_in_the_log()
  exercise_one_stream_that_cannot_be_written_leaves_the_other()
  exercise_shutdown_settles_a_turn_whose_child_fails_to_close()
  exercise_an_interrupt_while_shutdown_waits_gives_the_turn_up()
  exercise_an_interrupt_while_the_worker_commits_leaves_the_turn_its_end()
  exercise_an_interrupt_as_the_turn_is_given_up_on_does_not_lose_it()
  exercise_a_shortened_deadline_ends_the_wait_for_the_worker()
  exercise_a_late_worker_is_told_before_it_is_given_up_on()
  exercise_a_worker_that_was_told_has_its_second_in_a_shortened_shutdown()
  exercise_an_interrupt_as_a_late_worker_is_told_is_raised_at_the_end()
  exercise_shutdown_waits_in_short_steps()
  exercise_nothing_that_is_queued_reaches_a_runner_that_goes_down()
  exercise_threads_that_qt_would_wait_for_are_counted()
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

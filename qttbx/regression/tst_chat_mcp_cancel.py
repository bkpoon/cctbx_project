"""A tool call that a Stop can leave.

A worker waits for its MCP tool call on one thread, and the call runs on the
event loop of the connection, on another. A Stop ends the wait whatever the
loop is doing, and so does the end of the wait's own time. The call is then
answered once, with how far it had got, and what comes of it later is dropped.

The server is in-process. It runs on the loop of the connection, so a test
that holds the loop's thread holds the call, the client and the server at one
point. The time that the wait goes by is the test's, too: it stands still until
the test moves it.

Only the exercises with a server need ``fastmcp``. The others give the
connection a client of their own, and run where it is not installed.
"""

import asyncio
import base64
import contextlib
import functools
import gc
import json
import shutil
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

from libtbx.utils import format_cpu_times, null_out

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qttbx.widgets.chat.agent import mcp_client
from qttbx.widgets.chat.agent.base import ToolSpec
from qttbx.widgets.chat.agent.errors import CancelToken
from qttbx.widgets.chat.agent.events import ToolUseRequested, TurnDone
from qttbx.widgets.chat.agent.mcp_client import McpServerConnection
from qttbx.widgets.chat.agent.turn import KIND_CANCELLED

from tst_chat_session_turn import _session, _tool_results, _user


# Where the loop is held, in the order in which a call gets there.
BEFORE_START = "before the call's coroutine starts"
BEFORE_STEP = "after the call's look at the token, before its first step"
BEFORE_WRITE = "in the client, before the request is written"
WRITTEN = "in the client, after the request is written"
INVOKED = "in the tool, on the server"

_IMAGE = SimpleNamespace(type="image", mimeType="image/png",
                         data=base64.b64encode(b"the bytes").decode())
_LATE = SimpleNamespace(is_error=False, content=[
  SimpleNamespace(type="text", text="job_042"), _IMAGE])


# ---- what a test holds -----------------------------------------------------

class _Pause:
  """Holds the thread that calls it, the first time, until it is let go."""

  def __init__(self):
    self.reached = threading.Event()
    self.release = threading.Event()

  def __call__(self):
    if not self.reached.is_set():
      self.reached.set()
      self.release.wait(60)


class _Clock:
  """The time as the wait for a call sees it. Every look at it is counted, so
  a test knows when the worker has gone round once more."""

  def __init__(self):
    self._changed = threading.Condition()
    self._now = 0.0
    self._looks = 0

  def monotonic(self):
    with self._changed:
      self._looks += 1
      self._changed.notify_all()
      return self._now

  def advance(self, seconds):
    with self._changed:
      self._now += seconds

  def let_worker_look(self, times=4):
    with self._changed:
      goal = self._looks + times
      assert self._changed.wait_for(lambda: self._looks >= goal, 10), \
        "the worker is blocked, and looks at nothing"


class _Worker:
  """``fn()`` on a daemon thread, with a bounded wait for it."""

  def __init__(self, fn):
    self.result = self.error = None

    def work():
      try:
        self.result = fn()
      except BaseException as exc:
        self.error = exc

    self.thread = threading.Thread(target=work, daemon=True)
    self.thread.start()

  def waits(self):
    return self.thread.is_alive()

  def finish(self):
    self.thread.join(10)
    assert not self.thread.is_alive(), "the worker is still waiting"
    if self.error is not None:
      raise self.error
    return self.result


class _Wire:
  """The client's end of the stream to the server. It counts the tool requests
  that are written."""

  def __init__(self, stream, case):
    self._stream = stream
    self._case = case

  async def send(self, item):
    message = getattr(item, "message", None)
    message = getattr(message, "root", message)
    call = getattr(message, "method", None) == "tools/call"
    if call and self._case.point == BEFORE_WRITE:
      self._case.pause()
    await self._stream.send(item)
    if call:
      self._case.written += 1
      if self._case.point == WRITTEN:
        self._case.pause()

  async def __aenter__(self):
    return self

  async def __aexit__(self, *exc):
    await self._stream.aclose()

  def __getattr__(self, name):
    return getattr(self._stream, name)


class _Client:
  """The connection's client. It counts the calls that enter, and keeps how
  each one ended."""

  def __init__(self, call_tool):
    self._call_tool = call_tool
    self.entries = 0
    self.ended = []

  async def call_tool(self, *args, **kwds):
    self.entries += 1
    how = "cancelled"
    try:
      result = await self._call_tool(*args, **kwds)
      how = "result"
      return result
    except Exception:
      how = "error"
      raise
    finally:
      self.ended.append(how)


@contextlib.contextmanager
def _patched(owner, name, value):
  real = getattr(owner, name)
  setattr(owner, name, value)
  try:
    yield real
  finally:
    setattr(owner, name, real)


def _eventually(predicate):
  for _ in range(1000):
    if predicate():
      return True
    threading.Event().wait(0.01)
  return False


async def _others():
  return asyncio.all_tasks() - {asyncio.current_task()}


class _Case:
  """A connection, and one call on it.

  Parameters
  ----------
  point : str, optional
      Where the loop is held. The call is then to a tool of a server, which
      does not answer before ``let_all_go``.
  call_tool : callable, optional
      ``async call_tool(...)`` in place of the client's, with no server.
  """

  def __init__(self, point=None, call_tool=None):
    self.point = point
    self.pause = _Pause()
    self.clock = _Clock()
    self.cancel = CancelToken()
    self.invoked = self.written = 0
    self.stored = []
    self.problems = []                 # what the loop has to complain about
    self.submitted = threading.Event()
    self.answer = asyncio.Event()
    self.workers = []
    storage = SimpleNamespace(
      store_attachment=lambda conv_id, data, mime: self.stored.append(data)
      or SimpleNamespace(sha256="0" * 64))
    self.conn = conn = McpServerConnection(
      SimpleNamespace(name="t"), None, storage, "c1", log=null_out())
    if call_tool is None:
      self._start_server()
      call_tool = conn._client.call_tool
    else:
      conn._start_loop()
      conn.state = conn.STATE_READY
    conn._client = self.client = _Client(call_tool)
    self._tasks = conn._run_async(_others(), timeout=10)
    conn._loop.call_soon_threadsafe(
      conn._loop.set_exception_handler,
      lambda loop, context: self.problems.append(context))
    real = conn._async_call

    def _async_call(*args, **kwds):
      self.submitted.set()
      return self._run(real(*args, **kwds))

    conn._async_call = _async_call

  def _start_server(self):
    from fastmcp import FastMCP
    from fastmcp.client.transports import memory
    app = FastMCP("t")

    @app.tool()
    async def start_job() -> str:
      self.invoked += 1
      if self.point == INVOKED:
        self.pause()
      await self.answer.wait()
      return "job_042"

    real = memory.create_client_server_memory_streams

    @contextlib.asynccontextmanager
    async def streams():
      async with real() as ((read, write), server):
        yield (read, _Wire(write, self)), server

    self.conn._inject_in_process_app(app)
    with _patched(memory, "create_client_server_memory_streams", streams):
      self.conn.start()

  async def _run(self, coro):
    if self.point == BEFORE_STEP:
      # Ahead of the task that the call makes, and after what the call does
      # in one go with making it.
      asyncio.get_running_loop().call_soon(self.pause)
    return await coro

  def call(self, name="start_job"):
    return self.conn.call_tool(name, {}, cancel=self.cancel)

  def work(self, fn):
    self.workers.append(_Worker(fn))
    return self.workers[-1]

  def hold_loop(self):
    self.conn._loop.call_soon_threadsafe(self.pause)
    assert self.pause.reached.wait(10), "the loop does not run"

  def start(self, fn=None):
    """Have a worker make the call, up to where the loop is held."""
    if self.point == BEFORE_START:
      self.hold_loop()
    worker = self.work(fn or self.call)
    assert self.submitted.wait(10)
    if self.point is not None:
      assert self.pause.reached.wait(10), "the call did not get there"
    return worker

  def let_all_go(self):
    """Let the loop go, and see everything of the call end on it.

    The tool does not answer before the calls that entered the client have
    ended. So that is by their own cancel.
    """
    self.pause.release.set()
    assert _eventually(lambda: len(self.client.ended) == self.client.entries), \
      "a call goes on in the client with nobody to answer"
    ended = list(self.client.ended)
    self.conn._loop.call_soon_threadsafe(self.answer.set)
    self.wait_for_tasks()
    assert self.client.ended == ended, self.client.ended
    return ended

  def wait_for_tasks(self):
    async def over():
      while await _others() - self._tasks:
        await asyncio.sleep(0.01)

    self.conn._run_async(over(), timeout=10)
    # A task whose exception nobody took says so when it is collected.
    gc.collect()
    self.conn._run_async(asyncio.sleep(0), timeout=10)
    assert self.problems == [], self.problems

  def close(self):
    self.cancel.set()
    self.clock.advance(1e6)
    self.pause.release.set()
    self.conn._loop.call_soon_threadsafe(self.answer.set)
    for worker in self.workers:
      worker.thread.join(10)
    self.conn.stop()


@contextlib.contextmanager
def _case(*args, **kwds):
  case = _Case(*args, **kwds)
  try:
    with _patched(mcp_client, "time", case.clock):
      yield case
  finally:
    case.close()


def _with_server(exercise):
  """Mark an exercise that starts a server. It is skipped, and says so, where
  there is no ``fastmcp`` to make one with."""
  @functools.wraps(exercise)
  def run():
    try:
      import fastmcp                                      # noqa: F401
    except ImportError:
      print("Skipped: %s: fastmcp not installed" % exercise.__name__)
      return
    exercise()
  return run


def _check_given_up(result, how_far, says):
  assert result.is_error is True, result
  assert [item.type for item in result.content] == ["text"], result
  assert says in result.content[0].text.lower(), result
  assert result.cancelled_as == how_far, result


def _check_counts(case, point, ended):
  """How often the call entered the client, was written, and was invoked on
  the server."""
  counted = (case.client.entries, case.written, case.invoked)
  allowed = {
    BEFORE_START: [(0, 0, 0)],
    BEFORE_STEP: [(0, 0, 0)],
    BEFORE_WRITE: [(1, 0, 0), (1, 1, 0), (1, 1, 1)],
    WRITTEN: [(1, 1, 0), (1, 1, 1)],
    INVOKED: [(1, 1, 1)]}[point]
  assert counted in allowed, (point, counted)
  assert ended == ["cancelled"] * case.client.entries, (point, ended)
  assert case.stored == [], point


def _how_far(point):
  return (mcp_client.NOT_DISPATCHED if point in (BEFORE_START, BEFORE_STEP)
          else mcp_client.UNCERTAIN)


_POINTS = (BEFORE_START, BEFORE_STEP, BEFORE_WRITE, WRITTEN, INVOKED)


# ---- a Stop, and a wait that runs out ---------------------------------------

@_with_server
def exercise_a_stop_returns_the_worker_while_the_loop_is_held():
  """Wherever the call is. What entered the client before the Stop has its
  grace, which the held loop cannot use. When the loop is let go, the call
  ends by its cancel, and one that had not entered the client never does."""
  for point in _POINTS:
    with _case(point) as case:
      worker = case.start()
      case.cancel.set()
      if _how_far(point) == mcp_client.UNCERTAIN:
        case.clock.let_worker_look()
        assert worker.waits(), (point, "the call was given no time to end")
        case.clock.advance(mcp_client.CANCEL_GRACE_SECONDS + 0.5)
      result = worker.finish()
      assert not case.pause.release.is_set(), "the loop was not held"
      _check_given_up(result, _how_far(point), "cancel")
      ended = case.let_all_go()
      _check_counts(case, point, ended)
      _check_given_up(result, _how_far(point), "cancel")


@_with_server
def exercise_a_stop_answers_the_call_once_when_the_loop_goes_on():
  """The loop is let go right after the Stop, and it is the call that says it
  was cancelled: the worker's own time stands still."""
  for point in _POINTS:
    with _case(point) as case:
      worker = case.start()
      case.cancel.set()
      case.pause.release.set()
      result = worker.finish()
      _check_given_up(result, _how_far(point), "cancel")
      _check_counts(case, point, case.let_all_go())


@_with_server
def exercise_a_wait_that_runs_out_gives_the_call_up():
  """With no Stop. The worker leaves at once, and the call is cancelled as
  soon as the loop runs, or never started."""
  for point in _POINTS:
    with _case(point) as case:
      worker = case.start()
      case.clock.let_worker_look()
      assert worker.waits(), (point, "the worker left before its time")
      case.clock.advance(1e4)
      result = worker.finish()
      assert not case.pause.release.is_set(), "the loop was not held"
      _check_given_up(result, _how_far(point), "timed out")
      _check_counts(case, point, case.let_all_go())
      assert not case.cancel.is_set(), "the turn itself was stopped"


def exercise_a_call_that_is_entering_cannot_be_given_up_as_never_sent():
  """The worker gives the call up between the operation's look at the token and
  its record that it enters. It has to wait for the record: otherwise it would
  say that the call was never sent, and the call would go on into the
  client."""
  pause = _Pause()

  class _SlowToken:
    def is_set(self):
      pause()
      return False

  call = mcp_client._ToolCall(_SlowToken())
  entering = _Worker(call.enter)
  try:
    assert pause.reached.wait(10)
    leaving = _Worker(call.give_up)
    leaving.thread.join(0.2)
  finally:
    pause.release.set()
  entering.finish()                    # it raises if it was refused
  assert leaving.finish() == mcp_client.UNCERTAIN, leaving.result


@_with_server
def exercise_a_stop_does_not_wait_for_a_stalled_loop():
  """The tool is at work when something else blocks the loop, so that nothing
  on it can look at the token."""
  with _case() as case:
    worker = case.start()
    assert _eventually(lambda: case.invoked == 1), "the tool was not invoked"
    case.hold_loop()
    case.cancel.set()
    case.clock.let_worker_look()
    case.clock.advance(mcp_client.CANCEL_GRACE_SECONDS + 0.5)
    result = worker.finish()
    assert not case.pause.release.is_set(), "the loop was not held"
    _check_given_up(result, mcp_client.UNCERTAIN, "cancel")


# ---- a call that does not end when it is cancelled --------------------------

class _Resisting:
  """A client's ``call_tool`` that goes on when it is cancelled, until it is
  let go with a result or an error. Nothing but the call itself keeps what it
  waits for."""

  def __init__(self):
    self.cancelled = threading.Event()
    self._waits_for = None

  async def __call__(self, *args, **kwds):
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:
      pass
    future = asyncio.get_running_loop().create_future()
    self._waits_for = weakref.ref(future)
    self.cancelled.set()
    return await future

  @property
  def kept(self):
    return self._waits_for() is not None

  def let_go(self, loop, outcome):
    def deliver():
      future = self._waits_for()
      if future is None:
        return
      if isinstance(outcome, Exception):
        future.set_exception(outcome)
      else:
        future.set_result(outcome)
    loop.call_soon_threadsafe(deliver)


def exercise_a_call_that_resists_its_cancel_is_left_after_the_grace():
  """The worker has its answer while the call is still at it. The connection
  keeps the call until it ends, and what it ends on is dropped: a result is not
  converted, so its image is not stored, and an error is not reported."""
  for outcome in (_LATE, RuntimeError("too late")):
    resisting = _Resisting()
    with _case(call_tool=resisting) as case, \
         _patched(mcp_client, "CANCEL_GRACE_SECONDS", 7.0):
      worker = case.start()
      assert _eventually(lambda: case.client.entries == 1)
      case.cancel.set()
      assert resisting.cancelled.wait(10), "the call was not cancelled"
      case.clock.let_worker_look()
      case.clock.advance(6.5)
      case.clock.let_worker_look()
      assert worker.waits(), "the worker left within the grace"
      case.clock.advance(1.0)
      result = worker.finish()
      assert case.client.ended == [], "the call was not held"
      _check_given_up(result, mcp_client.UNCERTAIN, "cancel")
      gc.collect()
      assert resisting.kept, "the call was dropped before it ended"
      resisting.let_go(case.conn._loop, outcome)
      assert _eventually(lambda: case.client.ended), "the call did not end"
      case.wait_for_tasks()
      assert case.stored == [], "a late image was stored"
      _check_given_up(result, mcp_client.UNCERTAIN, "cancel")
      assert not case.conn._left_behind, "the connection still keeps the call"


def exercise_a_stop_gives_a_call_no_more_time_than_its_wait_has():
  """The wait is nearly over when the Stop comes, and less is left of it than
  the grace. The worker leaves when the wait would have ended."""
  resisting = _Resisting()
  with _case(call_tool=resisting) as case, \
       _patched(mcp_client, "CANCEL_GRACE_SECONDS", 7.0):
    waits, real = [], case.conn._wait_for_call

    def noted(call, coro, timeout):
      waits.append(timeout)
      return real(call, coro, timeout)

    case.conn._wait_for_call = noted
    worker = case.start()
    assert _eventually(lambda: case.client.entries == 1)
    case.clock.let_worker_look()       # the wait counts from its first look
    case.clock.advance(waits[0] - 2.0)
    case.clock.let_worker_look()
    assert worker.waits(), "the worker left before its time"
    case.cancel.set()
    assert resisting.cancelled.wait(10), "the call was not cancelled"
    case.clock.let_worker_look()
    assert worker.waits(), "the call was given no time to end"
    case.clock.advance(2.5)
    result = worker.finish()
    assert case.client.ended == [], "the call was not held"
    _check_given_up(result, mcp_client.UNCERTAIN, "cancel")
    resisting.let_go(case.conn._loop, _LATE)
    assert _eventually(lambda: case.client.ended), "the call did not end"
    case.wait_for_tasks()


def exercise_a_result_that_comes_within_the_grace_is_returned():
  """The Stop is known on both sides by then. What the tool did stands, and is
  no cancelled call. An error that comes then says nothing about it."""
  for outcome in (_LATE, RuntimeError("closed")):
    resisting = _Resisting()
    with _case(call_tool=resisting) as case:
      worker = case.start()
      assert _eventually(lambda: case.client.entries == 1)
      case.cancel.set()
      assert resisting.cancelled.wait(10), "the call was not cancelled"
      case.clock.let_worker_look()
      assert worker.waits(), "the worker did not wait for the call to end"
      resisting.let_go(case.conn._loop, outcome)
      result = worker.finish()
      if outcome is _LATE:
        assert result.is_error is False, result
        assert result.cancelled_as == "", result
        assert result.content[0].text == "job_042", result
      else:
        _check_given_up(result, mcp_client.UNCERTAIN, "cancel")
      assert case.stored == []
      case.wait_for_tasks()


def exercise_an_error_after_a_stop_is_one_answer_whenever_it_comes():
  """The loop looks at the token now and then. The call can end on an error
  before it has seen the Stop, or after. The server may have the call in both
  cases, and the answer is the same."""
  async def before_the_look(*args, **kwds):
    case.cancel.set()                  # the loop cannot look before the error
    raise RuntimeError("closed")

  async def after_the_look(*args, **kwds):
    try:
      await asyncio.Event().wait()
    except asyncio.CancelledError:     # by this the loop has looked
      raise RuntimeError("closed")

  answers = []
  for call_tool in (before_the_look, after_the_look):
    with _case(call_tool=call_tool) as case:
      worker = case.start()
      if call_tool is after_the_look:
        assert _eventually(lambda: case.client.entries == 1)
        case.cancel.set()
      answers.append(worker.finish())
      assert case.client.ended == ["error"], case.client.ended
      _check_given_up(answers[-1], mcp_client.UNCERTAIN, "cancel")
      case.wait_for_tasks()
  assert answers[0] == answers[1], answers


def exercise_a_call_that_ends_by_itself_was_not_given_up():
  """A result, the tool's own error, one of the client, and a time-out of the
  client's: the wait for the call is over at once, and has not run out."""
  async def fails(*args, **kwds):
    raise RuntimeError("closed")

  async def takes_too_long(*args, **kwds):
    raise TimeoutError("not written in time")

  def answers(is_error):
    async def call_tool(*args, **kwds):
      return SimpleNamespace(is_error=is_error, content=_LATE.content[:1])
    return call_tool

  for call_tool, is_error, says in (
      (answers(False), False, "job_042"), (answers(True), True, "job_042"),
      (fails, True, "closed"),
      (takes_too_long, True, "not written in time")):
    with _case(call_tool=call_tool) as case:
      result = case.start().finish()
      assert result.is_error is is_error, result
      assert says in result.content[0].text, result
      assert result.cancelled_as == "", result
      case.wait_for_tasks()


# ---- in a turn --------------------------------------------------------------

@_with_server
def exercise_a_stopped_turn_has_one_answer_for_each_call():
  """The first call is with the server when the Stop comes, and the second is
  never made. Each has one answer in the transcript, which does not say how far
  the call got, and nothing changes when the first call ends."""
  with _case(INVOKED) as case:
    session, tmp = _session([[
      ToolUseRequested(id="u1", name="start_job", input={}),
      ToolUseRequested(id="u2", name="start_job", input={}),
      TurnDone(stop_reason="tool_use", finish="tool_use")]])
    try:
      results, events = [], []

      def handler(name, input, cancel):
        results.append(case.conn.call_tool(name, input, cancel=cancel))
        return results[-1]

      session.tools.register_mcp_tool(
        spec=ToolSpec(name="start_job", description="", input_schema={}),
        server_name="t", handler=handler, risk="read")
      session.on_event = events.append
      turn = session.new_turn()
      worker = case.start(lambda: session.run_turn(_user(), turn=turn))
      turn.request_cancel("stop")
      case.clock.let_worker_look()
      case.clock.advance(mcp_client.CANCEL_GRACE_SECONDS + 0.5)
      worker.finish()
      assert not case.pause.release.is_set(), "the loop was not held"
      assert turn.outcome.kind == KIND_CANCELLED, turn.outcome
      assert [r.cancelled_as for r in results] == [mcp_client.UNCERTAIN]
      answers = [
        ("u1", "Tool call failed: Cancelled", True),
        ("u2", "Cancelled before dispatch", True)]
      assert _tool_results(session.conv) == answers, _tool_results(session.conv)
      delivered = [type(event).__name__ for event in events]
      assert delivered.count("ToolResultsBatched") == 1, delivered

      def on_disk():
        return {path: path.read_text(encoding="utf-8")
                for path in Path(tmp).rglob("messages.json")}

      saved = on_disk()
      assert len(saved) == 1, sorted(saved)
      text, = saved.values()
      assert json.loads(text) and "Tool call failed: Cancelled" in text
      assert "cancelled_as" not in text, text
      assert mcp_client.UNCERTAIN not in text, text
      case.let_all_go()
      assert _tool_results(session.conv) == answers, "a second answer came"
      assert len(events) == len(delivered), "an event came late"
      assert on_disk() == saved, "the conversation was saved again"
      assert (case.client.entries, case.invoked) == (1, 1)
    finally:
      shutil.rmtree(tmp)


def exercise():
  exercise_a_stop_returns_the_worker_while_the_loop_is_held()
  exercise_a_stop_answers_the_call_once_when_the_loop_goes_on()
  exercise_a_wait_that_runs_out_gives_the_call_up()
  exercise_a_call_that_is_entering_cannot_be_given_up_as_never_sent()
  exercise_a_stop_does_not_wait_for_a_stalled_loop()
  exercise_a_call_that_resists_its_cancel_is_left_after_the_grace()
  exercise_a_stop_gives_a_call_no_more_time_than_its_wait_has()
  exercise_a_result_that_comes_within_the_grace_is_returned()
  exercise_an_error_after_a_stop_is_one_answer_whenever_it_comes()
  exercise_a_call_that_ends_by_itself_was_not_given_up()
  exercise_a_stopped_turn_has_one_answer_for_each_call()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

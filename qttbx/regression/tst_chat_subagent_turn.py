"""A child's turn, from the launch to the release of what was built for it.

A child runs on a ``Turn`` of its own whose parent is the turn that launched
it. ``run_child`` and the ``run_subagent`` handler end that turn on every path,
keep the record in the conversation that made the call, deliver nothing for a
child whose parent is over, and release the bundle once, on a thread nobody
has to wait for.
"""

import base64
import builtins
import contextlib
import hashlib
import io
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

from libtbx.utils import Sorry, format_cpu_times

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qttbx.regression.chat_test_support import hold_conversation
from qttbx.widgets.chat.agent import subagent
from qttbx.widgets.chat.agent.base import ToolSpec, cancel_drain_seconds_of
from qttbx.widgets.chat.agent.conversation import Conversation
from qttbx.widgets.chat.agent.errors import CancelToken, TurnCancelled
from qttbx.widgets.chat.agent.events import (
  CANCELLED, CLEAN, ImageEmitted, TextDelta, ToolUseRequested, TurnDone)
from qttbx.widgets.chat.agent.mcp_client import McpServerConnection
from qttbx.widgets.chat.agent.subagent import (
  digest_subject_paths, register_run_subagent, run_child)
from qttbx.widgets.chat.agent.turn import (
  CANCELLING, CLOSED, KIND_ABANDONED, KIND_CANCELLED, KIND_CRASHED,
  KIND_FINISHED, NOT_APPLICABLE, RUNNING, SETTLED, Turn, TurnOutcome, slot_for,
  undrained_turns)

from tst_chat_session_turn import _Gate, _Scripted, _user
from tst_chat_subagent import (
  _FakeConnection, _UnstoppableConnection, _bundle, _parent, _tool_result)


_DONE = TurnDone(stop_reason="end_turn", finish=CLEAN)
_IMAGE = ImageEmitted(id="i1", mime="image/png", data=b"the bytes")


class _Child(_Scripted):
  """A child's agent. It notes what each call of ``stream_turn`` came with,
  and counts its closes. ``heeds`` is whether it ends its stream when its
  token is set, as a backend does."""

  def __init__(self, scripts, heeds=True):
    super().__init__(scripts)
    self.heeds = heeds
    self.asked = 0
    self.turns = []                    # the turn that was running on it
    self.was_cancelled = []            # and whether its token was set by then
    self.entered = 0                   # turns run by a session, asked or not
    self.closed = 0
    self.on_close = lambda: None

  def stream_turn(self, conversation, tools, cancel):
    self.asked += 1
    self.turns.append(slot_for(self).turn)
    self.was_cancelled.append(cancel.is_set())
    return self._stream(super().stream_turn(conversation, tools, cancel),
                        cancel)

  def _stream(self, events, cancel):
    while not (self.heeds and cancel.is_set()):
      try:
        event = next(events)
      except StopIteration:
        return
      if self.heeds and cancel.is_set():
        break
      yield event
    yield TurnDone(stop_reason="cancelled", finish=CANCELLED)

  def resume_point(self):
    self.entered += 1                  # a session asks this of every turn
    return None

  def close(self):
    self.closed += 1
    self.on_close()


class _StuckConnection(_FakeConnection):
  """Its ``stop()`` does not return until it is let go."""

  def __init__(self, name="stuck", fails=False):
    super().__init__(name)
    self.gate = _Gate()
    self.fails = fails
    self.thread = None

  def stop(self):
    super().stop()
    self.thread = threading.current_thread()
    self.gate()
    if self.fails:
      raise RuntimeError("server already gone")


class _Worker:
  """``fn()`` on a daemon thread, with a bounded wait for it."""

  def __init__(self, fn):
    self.result = self.error = None

    def work():
      try:
        self.result = fn()
      except BaseException as e:
        self.error = e

    self.thread = threading.Thread(target=work, daemon=True)
    self.thread.start()

  def finish(self):
    self.thread.join(10)
    assert not self.thread.is_alive(), "the caller is still waiting"
    return self


class _Case:
  """A parent session in the middle of a turn, a child's turn admitted on it,
  and the bundle that was built for the child."""

  def __init__(self, scripts=None, heeds=True, conns=None):
    self.tmp = tempfile.mkdtemp()
    self.parent, self.storage = _parent(self.tmp)
    self.log = self.parent.log = io.StringIO()
    self.conv_id = self.parent.conv.meta.id
    self.parent.turn = self.parent.new_turn()
    self.turn = Turn(self.conv_id, parent=self.parent.turn)
    self.gate = _Gate()
    self.agent = _Child(
      [[TextDelta(text="FINDINGS"), _DONE]] if scripts is None else scripts,
      heeds=heeds)
    self.conns = ([_FakeConnection("a"), _FakeConnection("b")]
                  if conns is None else conns)
    self.annotated = []                # what the annotator was called with
    self.bundle = _bundle([], agent=self.agent, connections=self.conns)
    self.bundle.annotate_result = (
      lambda record, cancel: self.annotated.append((record, cancel)))

  def start(self, cancel=None, **kwargs):
    kwargs.setdefault("turn", self.turn)
    kwargs.setdefault("parent_turn", self.parent.turn)
    kwargs.setdefault("max_turns", 5)
    session = kwargs.pop("session", self.parent)
    cancel = cancel if cancel is not None else CancelToken()
    return _Worker(lambda: run_child(
      session, "look", self.bundle, cancel, "t1", **kwargs))

  def run(self, cancel=None, **kwargs):
    return self.start(cancel, **kwargs).finish()

  def record(self, cancel=None, **kwargs):
    worker = self.run(cancel, **kwargs)
    if worker.error is not None:
      raise worker.error
    return worker.result

  def released(self, turn=None):
    """How often the agent was closed and each connection stopped, once the
    release is over."""
    turn = turn or self.turn
    assert turn.wait_drained(5), "the child's turn is not drained"
    return [self.agent.closed] + [conn.stopped for conn in self.conns]

  def files(self):
    """The records and images on disk: ``(conversation, kind)`` of each."""
    root = self.storage.root / "conversations"
    return sorted((path.parent.parent.name, path.parent.name)
                  for kind in ("subagents", "attachments")
                  for path in root.glob("*/%s/*" % kind))

  def check_over(self, kind, turn=None):
    turn = turn or self.turn
    assert turn.outcome is not None, "the child's turn is still open"
    assert turn.outcome.kind == kind, turn.outcome
    assert turn.state == SETTLED, "the child's turn is %s" % turn.state
    assert turn.settle_result == NOT_APPLICABLE, turn.settle_result
    assert slot_for(self.agent).turn is None, "the slot is still taken"

  def close_parent(self):
    self.parent.turn.close(TurnOutcome(kind=KIND_FINISHED, finish=CLEAN))

  def close(self):
    self.gate.release.set()
    for conn in self.conns:
      if isinstance(conn, _StuckConnection):
        conn.gate.release.set()
    shutil.rmtree(self.tmp, ignore_errors=True)


@contextlib.contextmanager
def _case(*args, **kwargs):
  case = _Case(*args, **kwargs)
  try:
    yield case
  finally:
    case.close()


@contextlib.contextmanager
def _patched(owner, name, value):
  real = getattr(owner, name)
  setattr(owner, name, value)
  try:
    yield real
  finally:
    setattr(owner, name, real)


def _raiser(exc):
  def fail(*args, **kwds):
    raise exc
  return fail


# ---- before the child runs -------------------------------------------------

def exercise_a_failure_before_the_child_runs_releases_what_was_built():
  """The files are hashed, and the conversation and the session made, after
  the bundle exists: a failure in any of them is the caller's to see, and
  leaves nothing open."""
  failed = RuntimeError("no such luck")
  cases = [
    ("digest_subject_paths", _raiser(failed), failed, "no such luck"),
    ("Conversation", SimpleNamespace(new=_raiser(failed)), failed,
     "no such luck"),
    ("AgentSession", _raiser(failed), failed, "no such luck")]
  for exc, says in ((ValueError(), "ValueError"),
                    (KeyboardInterrupt("ctrl-c"), "ctrl-c")):
    cases.append(("digest_subject_paths", _raiser(exc), exc, says))
  for name, stub, exc, says in cases:
    with _case() as case:
      with _patched(subagent, name, stub):
        error = case.run(subject_paths=["/m.pdb"]).error
      assert error is exc, (name, repr(error))
      released = case.released()
      assert released == [1, 1, 1], (name, released)
      case.check_over(KIND_CRASHED)
      assert case.turn.outcome.error == says, (name, case.turn.outcome)
      assert case.agent.asked == 0 and case.files() == [], name
  with _case() as case:
    error = case.run(max_turns=0).error
    assert isinstance(error, Sorry) and "at least 1" in str(error), error
    assert case.released() == [1, 1, 1]
    case.check_over(KIND_CRASHED)
    assert "at least 1" in case.turn.outcome.error, case.turn.outcome
    assert case.agent.asked == 0 and case.files() == []


def exercise_a_failure_after_a_cancel_closes_the_turn_as_cancelled():
  with _case() as case:
    failed = RuntimeError("no such luck")

    def digest(paths, cancel):
      case.parent.turn.request_cancel("stop")
      raise failed

    with _patched(subagent, "digest_subject_paths", digest):
      assert case.run().error is failed
    case.check_over(KIND_CANCELLED)
    assert case.turn.outcome.driver_cancel == "stop", case.turn.outcome
    assert case.released() == [1, 1, 1]


def exercise_a_cancel_during_the_hashing_keeps_the_digests():
  """The files were all hashed by the time the hashing could have seen it. The
  child is then entered cancelled, and its record has every digest and says
  that it was cancelled."""
  digests = {"/m.pdb": "0a", "/m.mtz": "1b"}
  with _case() as case:
    def digest(paths, cancel):
      assert paths == ["/m.pdb", "/m.mtz"], paths
      assert cancel is case.turn.cancel, "the hashing has no token to look at"
      case.parent.turn.request_cancel("stop")
      return dict(digests)

    with _patched(subagent, "digest_subject_paths", digest):
      record = case.record(subject_paths=["/m.pdb", "/m.mtz"])
    assert case.agent.was_cancelled == [True], case.agent.was_cancelled
    assert record.incomplete_reason == "cancelled", record.incomplete_reason
    assert "cancelled before it finished" in record.final_text, \
      record.final_text
    stored = case.storage.load_subagent(case.conv_id, record.sub_id)
    assert stored.subject_digests == digests, stored.subject_digests
    assert stored.incomplete_reason == "cancelled", stored.incomplete_reason
    assert case.released() == [1, 1, 1]


# ---- the files a child is sent to examine ----------------------------------

class _LargeFile:
  """Read in fifty chunks. ``on_read(n)`` is called in the ``n``th read."""

  def __init__(self, on_read):
    self.on_read = on_read
    self.asked = []                    # the size of each chunk asked for

  def read(self, size=-1):
    self.asked.append(size)
    self.on_read(len(self.asked))
    return b"x" if len(self.asked) <= 50 else b""

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    pass

  close = __exit__


@contextlib.contextmanager
def _large_file(folder, gate, at=((1, 2),), on_read=lambda k, n: None):
  """A file that is large to whoever opens it.

  Yields its path, and a list with what it was read from each time it was
  opened. ``on_read(k, n)`` is called in the ``n``th read after the ``k``th
  opening, and then the reader is held at ``gate`` if ``(k, n)`` is in ``at``.
  """
  path = os.path.join(os.path.realpath(folder), "map.mrc")
  Path(path).write_bytes(b"small")
  opened = []

  def opener(file, *args, **kwds):
    if file != path:
      return real(file, *args, **kwds)
    k = len(opened) + 1

    def reads(n):
      on_read(k, n)
      if (k, n) in at:
        gate()

    opened.append(_LargeFile(reads))
    return opened[-1]

  with _patched(builtins, "open", opener) as real:
    try:
      yield path, opened
    finally:
      gate.release.set()


def exercise_a_large_file_is_hashed_until_the_token_is_set():
  """The token is looked at between chunks, which are of a size that is read
  in a moment. With no Stop, and with no token, the digest is that of the
  whole file."""
  whole = hashlib.sha256(b"x" * 50).hexdigest()
  for stop in (True, False, None):
    tmp, gate = tempfile.mkdtemp(), _Gate()
    try:
      token = None if stop is None else CancelToken()
      with _large_file(tmp, gate) as (path, opened):
        other = os.path.join(os.path.dirname(path), "model.pdb")
        Path(other).write_bytes(b"ATOM")
        worker = _Worker(lambda: digest_subject_paths([other, path], token))
        assert gate.reached.wait(10)
        if stop:
          token.set()
        gate.release.set()
        worker.finish()
      large, = opened
      assert all(0 < size <= 16 * 1024 ** 2 for size in large.asked), \
        large.asked
      if stop:
        assert isinstance(worker.error, TurnCancelled), (
          repr(worker.error), worker.result)
        assert len(large.asked) <= 3, "%d chunks were read" % len(large.asked)
      else:
        assert worker.error is None, repr(worker.error)
        assert worker.result == {
          other: hashlib.sha256(b"ATOM").hexdigest(), path: whole}, (
            stop, worker.result)
    finally:
      shutil.rmtree(tmp)


def exercise_no_file_is_opened_once_the_token_is_set():
  """Not even to read its first chunk, which a slow disk can take long for."""
  tmp, gate, token = tempfile.mkdtemp(), _Gate(), CancelToken()
  token.set()
  try:
    with _large_file(tmp, gate) as (path, opened):
      worker = _Worker(lambda: digest_subject_paths([path], token)).finish()
    assert isinstance(worker.error, TurnCancelled), (
      repr(worker.error), worker.result)
    assert opened == [], "the file was opened"
  finally:
    shutil.rmtree(tmp)


def exercise_only_a_regular_file_is_opened_to_be_hashed():
  """A pipe is not: opening it would wait for somebody to write to it. It has
  no digest, like a file that cannot be read, and the files beside it have
  theirs."""
  if not hasattr(os, "mkfifo"):
    print("Skipped: exercise_only_a_regular_file_is_opened_to_be_hashed: "
          "no named pipes on this platform")
    return
  tmp = os.path.realpath(tempfile.mkdtemp())
  try:
    pipe, link, model, folder = (
      os.path.join(tmp, name) for name in ("pipe", "link", "model", "folder"))
    os.mkfifo(pipe)
    os.symlink(pipe, link)
    os.mkdir(folder)
    Path(model).write_bytes(b"ATOM")
    worker = _Worker(
      lambda: digest_subject_paths([pipe, link, folder, model]))
    try:
      worker.finish()
    finally:
      while worker.thread.is_alive():  # it waits for a writer: be one
        try:
          os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
          pass
        worker.thread.join(0.01)
    assert worker.error is None, repr(worker.error)
    assert worker.result == {
      pipe: "", link: "", folder: "",
      model: hashlib.sha256(b"ATOM").hexdigest()}, worker.result
  finally:
    shutil.rmtree(tmp)


def exercise_a_cancel_part_way_through_the_hashing_records_no_file():
  """Its child ends as one does whose turn was cancelled before it ran, and
  the record names no file, so that nothing can take it for a review of one."""
  def ended(case, record):
    stored = case.storage.load_subagent(case.conv_id, record.sub_id)
    assert case.released() == [1, 1, 1]
    return [(r.incomplete_reason, r.final_text, r.subject_digests)
            for r in (record, stored)] + [
              case.agent.was_cancelled, case.turn.outcome]

  with _case() as case:
    case.parent.turn.request_cancel("stop")
    expected = ended(case, case.record())
    assert expected[0][0] == "cancelled" and expected[0][2] == {}, expected
  with _case() as case, _large_file(case.tmp, case.gate) as (path, _opened):
    model = os.path.join(os.path.dirname(path), "model.pdb")
    Path(model).write_bytes(b"ATOM")
    worker = case.start(subject_paths=[model, path])
    assert case.gate.reached.wait(10)
    case.parent.turn.request_cancel("stop")
    case.gate.release.set()
    assert worker.finish().error is None, repr(worker.error)
    got = ended(case, worker.result)
    assert got == expected, (got, expected)
  for end in _ENDS:
    with _case() as case, _large_file(case.tmp, case.gate) as (path, _opened):
      worker = case.start(subject_paths=[path])
      assert case.gate.reached.wait(10)
      end(case)
      case.gate.release.set()
      error = worker.finish().error
      assert isinstance(error, TurnCancelled), (end.__name__, repr(error))
      assert case.agent.entered == 0, (end.__name__, "its session was run")
      assert case.files() == [], end.__name__
      assert case.log.getvalue() == "", case.log.getvalue()
      case.check_over(KIND_ABANDONED)
      assert case.released() == [1, 1, 1], end.__name__


# ---- whose child it is -----------------------------------------------------

def _elsewhere(case):
  """Move the parent's session on to another conversation."""
  other = Conversation.new(profile_name="parent", model="parent-model")
  _storage, lease = hold_conversation(other, storage=case.storage)
  assert case.storage.save(other, lease=lease)
  case.parent.conv, case.parent.lease = other, lease


def exercise_the_record_stays_in_the_conversation_that_made_the_call():
  """Whatever the session has moved on to, before the child starts or while
  it runs, its record and its images are the calling conversation's."""
  for when in ("before", "during", "during, with no parent turn"):
    move = []
    with _case([[lambda: move and _elsewhere(move[0]),
                 TextDelta(text="see the map"), _IMAGE, _DONE]]) as case:
      a = case.conv_id
      if when == "before":
        _elsewhere(case)
      else:
        move.append(case)
      if when.endswith("no parent turn"):
        record = case.record(turn=None, parent_turn=None)
      else:
        record = case.record()
      assert case.parent.conv.meta.id != a, when
      filed_under = case.agent.attachment_conv_id_for(case.parent.conv)
      assert filed_under == a, (when, "images are filed elsewhere")
      assert record.parent_conversation_id == a, (when, "record names another")
      assert case.files() == [(a, "attachments"), (a, "subagents")], (
        when, case.files())


def exercise_a_direct_callers_child_has_no_parent():
  """A caller that names no turn gets a child with no parent, whatever turn
  the session is on and whoever has the token. The child shares the token."""
  for whose in ("the session's turn", "nobody"):
    with _case() as case:
      launching = case.parent.turn
      token = launching.cancel if whose != "nobody" else CancelToken()
      record = case.record(token, turn=None, parent_turn=None)
      turn, = case.agent.turns
      assert turn.parent is None, (whose, "a parent was looked up")
      assert turn.cancel is token, (
        whose, "the child would not see its caller's cancel")
      assert turn.conv_id == case.conv_id, (whose, turn.conv_id)
      assert record.parent_conversation_id == case.conv_id, whose
      assert case.files() == [(case.conv_id, "subagents")], case.files()
      assert case.released(turn) == [1, 1, 1], whose
      case.check_over(KIND_FINISHED, turn)
  # The session can be a stand-in that has no turn at all.
  with _case() as case:
    session = SimpleNamespace(conv=case.parent.conv, storage=case.storage,
                              depth=0, log=case.log)
    record = case.record(turn=None, parent_turn=None, session=session)
    assert record.incomplete_reason == "", record.incomplete_reason


def exercise_a_childs_turn_is_in_the_conversation_of_its_parent():
  """The one that made the call, although the session is on another by the
  time the turn is made, by the handler or by ``run_child``."""
  for made_by in ("the handler", "run_child"):
    with _case() as case:
      _elsewhere(case)
      if made_by == "run_child":
        case.record(turn=None)
      else:
        worker, _ = _call(case, lambda *args, **kwds: case.bundle)
        assert worker.error is None, repr(worker.error)
      turn, = case.agent.turns
      assert turn is not case.turn and turn.parent is case.parent.turn
      assert turn.conv_id == case.conv_id, (
        made_by, "the child's turn is in another conversation")
      assert case.files() == [(case.conv_id, "subagents")], (
        made_by, case.files())


def exercise_a_child_is_given_a_turn_of_the_parent_that_is_named():
  with _case() as case:
    named = Turn(case.conv_id)
    case.record(case.parent.turn.cancel, turn=None, parent_turn=named)
    turn, = case.agent.turns
    assert turn.parent is named, turn.parent
    assert turn.cancel is not named.cancel, "the token is shared"
    assert turn.conv_id == case.conv_id, turn.conv_id
    assert case.released(turn) == [1, 1, 1]
    case.check_over(KIND_FINISHED, turn)
  # The turn given decides, not the token beside it.
  with _case() as case:
    token = CancelToken()
    token.set()
    record = case.record(token)
    assert case.agent.turns == [case.turn], case.agent.turns
    assert record.incomplete_reason == "", record.incomplete_reason


# ---- a child whose parent is over ------------------------------------------

def _closes(case):
  case.close_parent()


def _closes_and_settles(case):
  case.close_parent()
  case.parent.turn.settle()


def _abandons(case):
  case.parent.turn.abandon("timeout")


_ENDS = (_closes, _closes_and_settles, _abandons)


def exercise_a_child_whose_parent_is_over_is_not_run():
  for end in _ENDS:
    with _case() as case:
      end(case)
      assert case.turn.state == CLOSED, case.turn.state
      error = case.run().error
      assert isinstance(error, TurnCancelled), (end.__name__, repr(error))
      assert case.agent.asked == 0, "the model was asked"
      assert case.agent.entered == 0, "its session was run"
      assert case.files() == [] and case.annotated == []
      case.check_over(KIND_ABANDONED)
      assert case.released() == [1, 1, 1]


def exercise_the_files_of_a_child_that_is_not_run_are_not_hashed():
  """They can be large, and what was built for the child is held until they
  are read. The parent is asked for again after that: one that ends while
  they are read has its child not run either."""
  for end in _ENDS:
    for when in ("before", "meanwhile"):
      with _case() as case:
        hashed = []

        def digest(paths, cancel):
          hashed.append(paths)
          if when == "meanwhile":
            end(case)
          return {}

        if when == "before":
          end(case)
        with _patched(subagent, "digest_subject_paths", digest):
          error = case.run(subject_paths=["/map.mrc"]).error
        where = (end.__name__, when)
        assert isinstance(error, TurnCancelled), (where, repr(error))
        expected = [] if when == "before" else [["/map.mrc"]]
        assert hashed == expected, (where, hashed)
        assert case.agent.entered == 0, (where, "its session was run")
        assert case.files() == [] and case.annotated == [], where
        case.check_over(KIND_ABANDONED)
        assert case.released() == [1, 1, 1], where


def exercise_a_child_whose_parent_ends_meanwhile_stores_nothing():
  """Its parent's end finds the child in the middle of a reply. What the
  child goes on to do reaches neither the disk nor the caller."""
  for end in _ENDS:
    with _case(heeds=False, scripts=[]) as case:
      case.agent.scripts.append([
        TextDelta(text="partial"), case.gate, TextDelta(text=" and more"),
        _IMAGE, _DONE])
      worker = case.start()
      assert case.gate.reached.wait(10)
      end(case)
      assert case.turn.state == CLOSED, case.turn.state
      case.gate.release.set()
      error = worker.finish().error
      assert isinstance(error, TurnCancelled), (
        end.__name__, repr(error), worker.result)
      assert case.files() == [], (end.__name__, case.files())
      assert case.annotated == [], "a stale child was annotated"
      case.check_over(KIND_ABANDONED)
      assert case.turn.outcome.error == "parent", case.turn.outcome
      assert case.released() == [1, 1, 1]
      assert case.log.getvalue().splitlines() == [], case.log.getvalue()[:-1]


def exercise_an_image_of_a_stale_childs_mcp_tool_is_not_stored():
  """The parent ends while the tool of a child is at work, and its result, an
  image, comes right after. The connection stores the images of a result
  itself, in the parent's conversation, as it does here for a child whose
  parent goes on."""
  image = SimpleNamespace(type="image", mimeType="image/png",
                          data=base64.b64encode(b"the bytes").decode())
  for end in (None,) + _ENDS:
    with _case(scripts=[
        [ToolUseRequested(id="u1", name="shot", input={}),
         TurnDone(stop_reason="tool_use", finish="tool_use")],
        [TextDelta(text="see the map"), _DONE]]) as case:

      class _Client:
        async def call_tool(self, name, input, timeout, raise_on_error):
          if end is not None:
            end(case)
          return SimpleNamespace(is_error=False, content=[image])

      conn = McpServerConnection(
        SimpleNamespace(name="srv"), None, case.storage, case.conv_id,
        log=case.log)
      conn._start_loop()
      conn._client, conn.state = _Client(), conn.STATE_READY
      case.bundle.tools.register_mcp_tool(
        spec=ToolSpec(name="shot", description="", input_schema={}),
        server_name="srv", risk="read",
        handler=lambda name, input, cancel: conn.call_tool(
          name, input, cancel=cancel))
      try:
        worker = case.run()
      finally:
        conn._stop_loop()
      kinds = [kind for _conv_id, kind in case.files()]
      if end is None:
        assert worker.error is None, repr(worker.error)
        assert kinds == ["attachments", "subagents"], kinds
      else:
        assert isinstance(worker.error, TurnCancelled), (
          end.__name__, repr(worker.error))
        assert kinds == [], (end.__name__, kinds)
        case.check_over(KIND_ABANDONED)


def exercise_a_child_that_finished_as_its_parent_ended_stores_nothing():
  """Its own outcome says it finished. That its parent is over is what
  counts."""
  with _case() as case:
    def stamp(conversation, bundle):
      case.close_parent()              # after the session closed the turn
      real(conversation, bundle)

    with _patched(subagent, "_stamp_provenance", stamp) as real:
      worker = case.run()
    assert case.files() == [], "a stale child's record was stored"
    assert case.annotated == [], "a stale child was annotated"
    assert isinstance(worker.error, TurnCancelled), (
      repr(worker.error), worker.result)
    case.check_over(KIND_FINISHED)
    assert case.released() == [1, 1, 1]


def exercise_a_failure_of_a_stale_child_is_logged_and_not_raised():
  """Nobody takes the error any more, so the log names it, in one line."""
  with _case(heeds=False, scripts=[]) as case:
    case.agent.scripts.append([
      TextDelta(text="partial"), case.gate, RuntimeError("agent exploded")])
    worker = case.start()
    assert case.gate.reached.wait(10)
    case.close_parent()
    case.gate.release.set()
    error = worker.finish().error
    assert isinstance(error, TurnCancelled), repr(error)
    lines = case.log.getvalue().splitlines()
    assert len(lines) == 1, lines
    assert "RuntimeError: agent exploded" in lines[0], lines
    assert case.files() == [] and case.released() == [1, 1, 1]

  def closes_and_fails(case, exc):
    def digest(paths, cancel):
      case.close_parent()
      raise exc
    with _patched(subagent, "digest_subject_paths", digest):
      return case.run().error

  with _case() as case:
    error = closes_and_fails(case, Sorry("not readable"))
    assert isinstance(error, TurnCancelled), repr(error)
    assert "Sorry: not readable" in case.log.getvalue(), case.log.getvalue()
    assert case.released() == [1, 1, 1]
  # An interrupt is not the child's failure.
  with _case() as case:
    interrupt = KeyboardInterrupt()
    error = closes_and_fails(case, interrupt)
    assert error is interrupt, repr(error)
    assert case.released() == [1, 1, 1]


def exercise_a_parent_that_ends_during_the_store_gets_no_annotation():
  """The record is a file and is written with no lock held, so it can land
  just after its parent's end. Nothing follows it."""
  for script, says in (([TextDelta(text="FINDINGS"), _DONE], ""),
                       ([TextDelta(text="F"), RuntimeError("agent exploded")],
                        "agent exploded")):
    with _case([script]) as case:
      real = case.storage.store_subagent

      def store(conv_id, record):
        real(conv_id, record)
        case.close_parent()

      case.storage.store_subagent = store
      worker = case.run()
      assert isinstance(worker.error, TurnCancelled), (
        repr(worker.error), worker.result)
      assert case.files() == [(case.conv_id, "subagents")], case.files()
      assert case.annotated == [], "a stale child was annotated"
      assert says in case.log.getvalue(), case.log.getvalue()
      assert case.released() == [1, 1, 1]


# ---- a child that is stopped -----------------------------------------------

def exercise_a_stopped_child_stores_what_it_had():
  """The Stop goes to the parent's turn and reaches the child through the
  child's own token and hooks. The parent has not ended, so the partial
  record is kept."""
  with _case(scripts=[]) as case:
    case.agent.scripts.append([
      TextDelta(text="partial"), case.gate, TextDelta(text=" and more"),
      _DONE])
    hooked = []
    case.turn.on_cancel(lambda: hooked.append(case.turn.state))
    worker = case.start()
    assert case.gate.reached.wait(10)
    case.parent.turn.request_cancel("stop")
    assert hooked == [CANCELLING], hooked
    assert case.turn.cancel is not case.parent.turn.cancel
    assert case.turn.cancel.is_set() and case.parent.turn.cancel.is_set()
    case.gate.release.set()
    assert worker.finish().error is None, repr(worker.error)
    record = worker.result
    assert record.incomplete_reason == "cancelled", record.incomplete_reason
    assert record.final_text.startswith("partial\n"), record.final_text
    stored = case.storage.load_subagent(case.conv_id, record.sub_id)
    assert stored.incomplete_reason == "cancelled", stored.incomplete_reason
    assert case.annotated == [], "a stopped child was annotated"
    assert case.turn.outcome.driver_cancel == "stop", case.turn.outcome
    assert case.released() == [1, 1, 1]


def exercise_what_the_annotator_adds_goes_to_the_parent_alone():
  """It is asked once about a child that finished, with the token that a Stop
  sets then: the parent's, or with no parent the caller's. The record on disk
  keeps the child's own words."""
  for parented in (True, False):
    with _case() as case:
      asked = []
      case.bundle.annotate_result = (
        lambda record, cancel: asked.append((record, cancel)) or "THE NOTE")
      if parented:
        token, record = case.parent.turn.cancel, case.record()
      else:
        token = CancelToken()
        record = case.record(token, turn=None, parent_turn=None)
      assert asked == [(record, token)], (parented, asked)
      assert record.final_text == "FINDINGS\n\nTHE NOTE", record.final_text
      stored = case.storage.load_subagent(case.conv_id, record.sub_id)
      assert stored.final_text == "FINDINGS", stored.final_text


def exercise_a_stop_while_a_child_is_annotated_leaves_the_note_out():
  """The annotator reads a large file when the Stop comes, and the next read
  would not return. The child had finished and was stored, so its report is
  the answer. The Stop is no failure of the annotator, and nothing is said of
  one."""
  with _case() as case:
    def stop(k, n):
      if n == 2:
        case.parent.turn.request_cancel("stop")

    with _large_file(case.tmp, case.gate, at=((1, 3),),
                     on_read=stop) as (path, opened):
      case.bundle.annotate_result = lambda record, cancel: (
        "THE NOTE %s" % digest_subject_paths([path], cancel))
      worker = case.run()              # with the gate closed
      assert worker.error is None, repr(worker.error)
      assert [len(large.asked) for large in opened] == [2], (
        "the file was read on")
    record = worker.result
    assert record.final_text == "FINDINGS", record.final_text
    assert record.incomplete_reason == "", record.incomplete_reason
    stored = case.storage.load_subagent(case.conv_id, record.sub_id)
    assert (stored.final_text, stored.incomplete_reason) == ("FINDINGS", "")
    assert case.log.getvalue() == "", case.log.getvalue()
    assert case.released() == [1, 1, 1]


def exercise_an_abandoned_child_with_no_parent_is_not_a_clean_one():
  """With no parent turn nothing is stale: the record is stored, and says
  that the child did not finish."""
  with _case(heeds=False, scripts=[]) as case:
    turn = Turn(case.conv_id)
    case.agent.scripts.append([
      TextDelta(text="partial"), lambda: turn.abandon("close"), _DONE])
    record = case.record(turn=turn, parent_turn=None)
    assert record.incomplete_reason == "cancelled", (
      "it reads as %r" % record.incomplete_reason)
    assert case.files() == [(case.conv_id, "subagents")], case.files()


# ---- the end of the child's turn, and the release --------------------------

def exercise_the_childs_turn_is_settled_however_it_ended():
  def stops(case):
    case.parent.turn.request_cancel("stop")

  def crashes(case):
    raise RuntimeError("agent exploded")

  for act, kind, error in ((lambda case: None, KIND_FINISHED, None),
                           (stops, KIND_FINISHED, None),
                           (crashes, KIND_CRASHED, RuntimeError)):
    with _case(scripts=[]) as case:
      case.agent.scripts.append([
        TextDelta(text="partial"), lambda: act(case), _DONE])
      worker = case.run()
      assert type(worker.error) is (error or type(None)), repr(worker.error)
      if act is stops:
        assert worker.result.incomplete_reason == "cancelled"
        assert case.turn.outcome.finish == CANCELLED, case.turn.outcome
      case.check_over(kind)
      assert case.released() == [1, 1, 1]
      assert slot_for(case.agent).ready(), "the agent's slot is not free"


def exercise_a_child_whose_agent_is_busy_is_a_crash():
  """The session refuses to start on an agent that is still at work, before
  it has done anything with the turn. The caller sees that refusal."""
  with _case() as case:
    slot, other = slot_for(case.agent), Turn(case.conv_id)
    slot.take(other)
    error = case.run().error
    assert isinstance(error, RuntimeError), repr(error)
    assert "live worker" in str(error), error
    assert case.turn.outcome.kind == KIND_CRASHED, case.turn.outcome
    assert "live worker" in case.turn.outcome.error, case.turn.outcome
    assert case.turn.state == SETTLED, case.turn.state
    assert slot.turn is other, "the slot of another turn was freed"
    assert case.agent.asked == 0
    path, = (case.storage.root / "conversations").glob("*/subagents/*")
    stored = case.storage.load_subagent(case.conv_id, path.stem)
    assert stored.incomplete_reason == "crashed", stored.incomplete_reason
    assert case.released() == [1, 1, 1]
    slot.free(other)


def exercise_nobody_waits_for_the_release():
  """A server can take half a minute to stop. The caller has its record by
  then, and the child's turn is what says that something is still open."""
  stuck = _StuckConnection()
  conns = [_FakeConnection("a"), stuck, _FakeConnection("b")]
  with _case(conns=conns) as case:
    worker = case.start()
    assert stuck.gate.reached.wait(10)
    record = worker.finish().result
    assert record.final_text == "FINDINGS", record.final_text
    case.check_over(KIND_FINISHED)
    assert not case.turn.drained, "drained with a server still stopping"
    assert not case.parent.turn.drained
    assert case.turn in undrained_turns()
    assert stuck.thread is not worker.thread and stuck.thread.daemon
    assert case.conns[2].stopped == 0
    stuck.gate.release.set()
    assert case.released() == [1, 1, 1, 1]
    assert case.turn not in undrained_turns() and case.parent.turn.drained


def exercise_a_release_that_fails_is_logged_and_is_over():
  with _case(conns=[_UnstoppableConnection("bad"),
                    _FakeConnection("b")]) as case:
    assert case.record().final_text == "FINDINGS"
    assert case.released() == [1, 1, 1]
    logged = case.log.getvalue()
    assert "server already gone" in logged, "logged: %r" % logged
  # The release may outlive the log it reports to.
  stuck = _StuckConnection(fails=True)
  with _case(conns=[stuck, _FakeConnection("b")]) as case:
    case.record()
    assert stuck.gate.reached.wait(10)
    case.log.close()
    stuck.gate.release.set()
    released = case.released()
    assert released == [1, 1, 1], released


def exercise_a_release_with_no_thread_to_run_on_is_done_at_once():
  """By the caller, as the last thing it does: the child's turn is settled
  and nothing runs on its agent any more."""
  real = threading.Thread.start

  def start(thread):
    if thread.name == "subagent-release":
      raise RuntimeError("can't start new thread")
    real(thread)

  for closed_log in (False, True):
    with _case() as case:
      if closed_log:
        case.log.close()
      found = []
      case.agent.on_close = lambda: found.append(
        (case.turn.state, slot_for(case.agent).turn))
      with _patched(threading.Thread, "start", start):
        worker = case.run()
      assert worker.error is None, repr(worker.error)
      released = [case.agent.closed] + [conn.stopped for conn in case.conns]
      assert released == [1, 1, 1], released
      assert found == [(SETTLED, None)], found
      assert case.turn.drained
      case.check_over(KIND_FINISHED)
      if not closed_log:
        assert "can't start new thread" in case.log.getvalue()


def exercise_a_bundle_is_released_when_no_turn_could_be_made():
  """There is then no turn for a thread to belong to."""
  with _case() as case:
    failed = RuntimeError("no turn")
    with _patched(subagent, "Turn", _raiser(failed)):
      assert case.run(turn=None).error is failed
    released = [case.agent.closed] + [conn.stopped for conn in case.conns]
    assert released == [1, 1, 1], released


# ---- the run_subagent handler ----------------------------------------------

def _call(case, build_child, args=None):
  """What the handler gives for one call of the tool from the parent."""
  register_run_subagent(case.parent.tools, build_child)
  turn = case.parent.turn
  cancel = turn.cancel if turn is not None else CancelToken()
  worker = _Worker(lambda: case.parent.tools.invoke_builtin(
    "run_subagent",
    args or {"task": "look", "profile": "p", "model": "m", "backend": "b"},
    cancel=cancel, session=case.parent, tool_use_id="t1")).finish()
  return worker, cancel


def exercise_a_refused_call_builds_nothing():
  for args, stub, says in (
      ({"task": "look", "subject_paths": ["/m.pdb"]},
       _raiser(Sorry("bad subject_paths")), "bad subject_paths"),
      ({"task": "  "}, subagent.normalize_subject_paths, "non-empty 'task'")):
    with _case() as case:
      built = []

      def build_child(*_args, **_kwds):
        built.append(1)
        return case.bundle

      with _patched(subagent, "normalize_subject_paths", stub):
        worker, _ = _call(case, build_child, args)
      assert isinstance(worker.error, Sorry), (says, repr(worker.error))
      assert says in str(worker.error), worker.error
      assert built == [], (says, "a child was built for a refused call")


def exercise_the_handler_hands_on_the_childs_turn():
  """The turn is made before the build, for the turn that made the call, and
  the child runs on that same turn."""
  for has_turn in (True, False):
    with _case() as case:
      if not has_turn:
        case.parent.turn = None
      calls = []

      def build_child(*args, **kwds):
        turn = kwds.get("turn")
        calls.append((args, kwds, turn and turn.state))
        return case.bundle

      worker, cancel = _call(case, build_child)
      assert worker.result == "FINDINGS", (worker.result, repr(worker.error))
      (args, kwds, state), = calls
      assert args == ("p", "m", "b") and list(kwds) == ["turn"], calls
      turn = kwds["turn"]
      assert state == RUNNING, state
      assert turn.parent is case.parent.turn, turn.parent
      assert turn.conv_id == case.conv_id, turn.conv_id
      assert (turn.cancel is cancel) == (not has_turn), (
        has_turn, "the child has the wrong token")
      assert case.agent.turns == [turn], "the child ran on another turn"
      assert case.released(turn) == [1, 1, 1]
      case.check_over(KIND_FINISHED, turn)


def exercise_the_handler_hands_on_the_files_the_child_is_to_look_at():
  """In a list, although a model may name a single one without. The record
  says what was in each."""
  digest = hashlib.sha256(b"ATOM").hexdigest()
  for alone in (True, False):
    with _case() as case:
      path = Path(case.tmp) / "m.pdb"
      path.write_bytes(b"ATOM")
      worker, _ = _call(
        case, lambda *args, **kwds: case.bundle,
        {"task": "look",
         "subject_paths": str(path) if alone else [str(path), " "]})
      assert worker.error is None, repr(worker.error)
      stored, = (case.storage.root / "conversations").glob("*/subagents/*")
      record = case.storage.load_subagent(case.conv_id, stored.stem)
      assert record.subject_digests == {str(path): digest}, (
        alone, record.subject_digests)


def exercise_a_build_that_fails_ends_the_childs_turn():
  """The handler made the turn, and nothing else is left to end it."""
  def stops(case):
    case.parent.turn.request_cancel("stop")

  for before, exc, kind, says in (
      (None, Sorry("no such profile"), KIND_CRASHED, "no such profile"),
      (stops, TurnCancelled(), KIND_CANCELLED, ""),
      (None, KeyboardInterrupt(), KIND_CRASHED, "KeyboardInterrupt")):
    with _case() as case:
      turns, entered = [], []

      def build_child(profile, model, backend, turn=None):
        turns.append(turn)
        if before is not None:
          before(case)
        raise exc

      with _patched(subagent, "run_child", lambda *a, **k: entered.append(1)):
        worker, _ = _call(case, build_child)
      assert worker.error is exc, repr(worker.error)
      assert entered == [], "a child that was not built was run"
      turn, = turns
      case.check_over(kind, turn)
      assert turn.outcome.error == says, turn.outcome
      assert turn.drained and case.files() == []


def _parent_calls(case, build_child):
  """Run the parent's turn, whose agent calls ``run_subagent`` once."""
  parent = case.parent
  register_run_subagent(parent.tools, build_child)
  parent.turn = None
  parent.agent = _Scripted([
    [ToolUseRequested(id="tu1", name="run_subagent", input={"task": "look"}),
     TurnDone(stop_reason="tool_use", finish="tool_use")],
    [TextDelta(text="answer"), _DONE]])
  return _Worker(lambda: parent.run_turn(_user()))


def exercise_a_parent_is_drained_once_its_child_is_released():
  stuck = _StuckConnection()
  with _case(conns=[stuck]) as case:
    worker = _parent_calls(case, lambda *args, **kwds: case.bundle)
    assert worker.finish().error is None, repr(worker.error)
    parent = case.parent
    result = _tool_result(parent.conv.messages, "tu1")
    assert result == (False, "FINDINGS"), result
    assert parent.turn.state == SETTLED, parent.turn.state
    assert stuck.gate.reached.wait(10)
    assert not parent.turn.drained, "drained before its child's release"
    assert parent.turn in undrained_turns()
    stuck.gate.release.set()
    assert parent.turn.wait_drained(5)
    assert case.files() == [(case.conv_id, "subagents")], case.files()
    turn, = case.agent.turns
    assert turn.parent is parent.turn
    assert case.released(turn) == [1, 1]


def exercise_a_child_at_work_counts_for_the_bound_of_its_parent():
  """The parent's worker returns when the child has. While that works, being
  stopped or not, whoever asks how long the parent's worker may take is told
  what the child's agent needs. Not while the child is built, nor once its
  work is over, when its record is stored."""
  building, seen = _Gate(), []
  with _case(scripts=[]) as case:
    case.agent.cancel_drain_seconds = 40.0
    case.agent.scripts.append([TextDelta(text="partial"), case.gate, _DONE])
    store = case.storage.store_subagent

    def store_subagent(*args, **kwds):
      seen.append(cancel_drain_seconds_of(case.parent.agent))
      return store(*args, **kwds)

    def build_child(*args, **kwds):
      building()
      return case.bundle

    case.storage.store_subagent = store_subagent
    worker = _parent_calls(case, build_child)
    agent = case.parent.agent
    try:
      assert building.reached.wait(10)
      assert cancel_drain_seconds_of(agent) == 5.0
      building.release.set()
      assert case.gate.reached.wait(10)
      assert cancel_drain_seconds_of(agent) == 40.0
      case.parent.turn.request_cancel("stop")
      assert cancel_drain_seconds_of(agent) == 40.0
    finally:
      building.release.set()
      case.gate.release.set()
    assert worker.finish().error is None, repr(worker.error)
    assert seen == [5.0], seen
    assert cancel_drain_seconds_of(agent) == 5.0


def exercise_a_build_stopped_with_its_parent_is_answered_as_cancelled():
  with _case() as case:
    def build_child(profile, model, backend, turn=None):
      case.parent.turn.request_cancel("stop")
      assert turn.cancel.is_set(), "the Stop did not reach the build"
      raise TurnCancelled()

    worker = _parent_calls(case, build_child)
    assert worker.finish().error is None, repr(worker.error)
    result = _tool_result(case.parent.conv.messages, "tu1")
    assert result == (True, "Cancelled during execution"), result
    assert case.parent.turn.wait_drained(5)
    assert case.files() == [], case.files()


def exercise():
  exercise_a_failure_before_the_child_runs_releases_what_was_built()
  exercise_a_failure_after_a_cancel_closes_the_turn_as_cancelled()
  exercise_a_cancel_during_the_hashing_keeps_the_digests()
  exercise_a_large_file_is_hashed_until_the_token_is_set()
  exercise_no_file_is_opened_once_the_token_is_set()
  exercise_only_a_regular_file_is_opened_to_be_hashed()
  exercise_a_cancel_part_way_through_the_hashing_records_no_file()
  exercise_the_record_stays_in_the_conversation_that_made_the_call()
  exercise_a_direct_callers_child_has_no_parent()
  exercise_a_childs_turn_is_in_the_conversation_of_its_parent()
  exercise_a_child_is_given_a_turn_of_the_parent_that_is_named()
  exercise_a_child_whose_parent_is_over_is_not_run()
  exercise_the_files_of_a_child_that_is_not_run_are_not_hashed()
  exercise_a_child_whose_parent_ends_meanwhile_stores_nothing()
  exercise_an_image_of_a_stale_childs_mcp_tool_is_not_stored()
  exercise_a_child_that_finished_as_its_parent_ended_stores_nothing()
  exercise_a_failure_of_a_stale_child_is_logged_and_not_raised()
  exercise_a_parent_that_ends_during_the_store_gets_no_annotation()
  exercise_a_stopped_child_stores_what_it_had()
  exercise_what_the_annotator_adds_goes_to_the_parent_alone()
  exercise_a_stop_while_a_child_is_annotated_leaves_the_note_out()
  exercise_an_abandoned_child_with_no_parent_is_not_a_clean_one()
  exercise_the_childs_turn_is_settled_however_it_ended()
  exercise_a_child_whose_agent_is_busy_is_a_crash()
  exercise_nobody_waits_for_the_release()
  exercise_a_release_that_fails_is_logged_and_is_over()
  exercise_a_release_with_no_thread_to_run_on_is_done_at_once()
  exercise_a_bundle_is_released_when_no_turn_could_be_made()
  exercise_a_refused_call_builds_nothing()
  exercise_the_handler_hands_on_the_childs_turn()
  exercise_the_handler_hands_on_the_files_the_child_is_to_look_at()
  exercise_a_build_that_fails_ends_the_childs_turn()
  exercise_a_parent_is_drained_once_its_child_is_released()
  exercise_a_child_at_work_counts_for_the_bound_of_its_parent()
  exercise_a_build_stopped_with_its_parent_is_answered_as_cancelled()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

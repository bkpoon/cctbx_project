"""The lifetime of one turn: ``qttbx.widgets.chat.agent.turn``.

A turn moves through four states and never backward. Everything a worker
does on its behalf goes through it, so that what arrives after the turn is
over publishes nothing.
"""

import concurrent.futures
import threading
import time

from libtbx.utils import format_cpu_times
from qttbx.widgets.chat.agent.conversation import (
  ContentBlock, Conversation, Message, now)
from qttbx.widgets.chat.agent.errors import CancelToken
from qttbx.widgets.chat.agent.storage import (
  SAVE_REFUSED, SAVE_SUPERSEDED, SAVE_WRITTEN)
from qttbx.widgets.chat.agent import turn as turn_module
from qttbx.widgets.chat.agent.turn import (
  CANCELLING, CLOSED, COMMITTED, FAILED, KIND_ABANDONED, KIND_FINISHED,
  NOT_APPLICABLE, RUNNING, SETTLED, Turn, TurnOutcome, slot_for,
  undrained_turns)


def _text(role, text):
  return Message(role=role, timestamp=now(),
                 content=[ContentBlock(type="text", data={"text": text})])


class _Store:
  """The calls a turn makes on storage, recorded."""

  def __init__(self):
    self.issued = 0
    self.floor = 0
    self.saved = []              # (snapshot, [texts], reindex, lease)
    self.closed = []             # (conversation, lease) of each close
    self.result = SAVE_WRITTEN
    self.raises = None
    self.on_issue = None
    self.on_save = None
    self.writable = False        # what a lease that says otherwise is told
    self.asked = []              # the leases it was asked about
    self.on_ask = None

  def can_write(self, lease):
    self.asked.append(lease)
    if self.on_ask is not None:
      self.on_ask()
    if self.writable:
      lease.unwritable = False
    return self.writable

  def issue_snapshot(self, conv_id):
    self.issued += 1
    number = self.issued
    if self.on_issue is not None:
      self.on_issue(number)
    return number

  def close_snapshot(self, conv_id, lease):
    self.closed.append((conv_id, lease))
    self.issued += 1
    self.floor = self.issued
    return self.issued

  def save_snapshot(self, conv, reindex=True, snapshot=None, lease=None):
    if self.on_save is not None:
      self.on_save()
    if self.raises is not None:
      raise self.raises
    self.saved.append((snapshot,
                       [m.content[0].data["text"] for m in conv.messages],
                       reindex, lease))
    return self.result


def _bound(store=None, lease=None, parent=None):
  """A turn bound to a conversation of one message, and what it is bound to."""
  conv = Conversation.new("p", "m")
  conv.append(_text("user", "hello"))
  events = []
  turn = Turn(conv.meta.id, parent=parent)
  turn.bind(conversation=conv, storage=store, lease=lease, sink=events.append)
  return turn, conv, events


def exercise_a_turn_moves_forward_through_its_states():
  turn, _conv, _events = _bound(_Store())
  assert turn.state == RUNNING
  assert turn.outcome is None and turn.settle_result is None
  assert not turn.cancel.is_set()
  turn.request_cancel("stop")
  assert turn.state == CANCELLING and turn.cancel.is_set()
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.state == CLOSED
  assert turn.settle() == COMMITTED
  assert turn.state == SETTLED and turn.settle_result == COMMITTED
  # Nothing moves it backward.
  turn.request_cancel("again")
  turn.close(TurnOutcome(kind="crashed"))
  assert turn.state == SETTLED
  assert turn.outcome.kind == KIND_FINISHED


def exercise_cancelling_may_be_skipped():
  turn, _conv, _events = _bound()
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.state == CLOSED and not turn.cancel.is_set()


def exercise_a_turn_takes_the_token_it_is_given():
  token = CancelToken()
  turn = Turn("c1", cancel=token)
  assert turn.cancel is token
  turn.request_cancel("stop")
  assert token.is_set()


def exercise_the_first_cancel_reason_is_kept():
  turn, _conv, _events = _bound()
  turn.request_cancel("timeout")
  turn.request_cancel("interrupt")
  out = turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert out.driver_cancel == "timeout"
  assert turn.outcome.driver_cancel == "timeout"


def exercise_the_reason_of_a_cancel_can_be_read_while_the_turn_runs():
  """A worker that winds down can do it differently for each reason, and has
  no outcome to read it from yet."""
  turn, _conv, _events = _bound()
  assert turn.cancel_reason == "", turn.cancel_reason
  turn.request_cancel("close")
  assert turn.cancel_reason == "close", turn.cancel_reason
  turn.request_cancel("stop")
  assert turn.cancel_reason == "close", "a later reason took its place"
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.cancel_reason == "close", turn.cancel_reason
  # A hook runs when the reason can already be read.
  turn, _conv, _events = _bound()
  seen = []
  turn.on_cancel(lambda: seen.append(turn.cancel_reason))
  turn.request_cancel("timeout")
  assert seen == ["timeout"], seen
  # Never cancelled; a veto is on the outcome alone.
  turn, _conv, _events = _bound()
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.cancel_reason == "", turn.cancel_reason
  turn.request_cancel("stop")
  assert turn.cancel_reason == "", turn.cancel_reason
  try:
    turn.cancel_reason = "close"
  except AttributeError:
    pass
  else:
    raise AssertionError("the reason can be changed from outside")


def exercise_every_reason_of_a_cancel_is_kept_in_order():
  """A turn is stopped, and then its window is closed while it winds down: the
  worker can see the second as well. That is all a later reason changes."""
  turn, _conv, _events = _bound()
  child = Turn("c1", parent=turn)
  ran = []
  turn.on_cancel(lambda: ran.append(turn.cancel_reasons))
  assert turn.cancel_reasons == (), turn.cancel_reasons
  for reason in ("stop", "close", "close"):
    turn.request_cancel(reason)
  assert turn.cancel_reasons == ("stop", "close"), turn.cancel_reasons
  assert turn.cancel_reason == "stop", turn.cancel_reason
  assert ran == [("stop",)], ran
  assert turn.state == CANCELLING, turn.state
  assert child.cancel_reasons == ("stop",), child.cancel_reasons
  out = turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert out.driver_cancel == "stop", out
  assert turn.cancel_reasons == ("stop", "close"), turn.cancel_reasons
  # The end of its parent is asked of a child in the same way.
  assert child.cancel_reasons == ("stop", "parent"), child.cancel_reasons
  assert child.outcome.driver_cancel == "stop", child.outcome
  # A veto comes when the worker is past reading it.
  turn.request_cancel("timeout")
  assert turn.cancel_reasons == ("stop", "close"), turn.cancel_reasons
  over, _conv, _events = _bound()
  over.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  over.request_cancel("stop")
  assert over.cancel_reasons == () and over.cancel_reason == "", (
    over.cancel_reasons, over.cancel_reason)
  try:
    turn.cancel_reasons = ()
  except AttributeError:
    pass
  else:
    raise AssertionError("the reasons can be changed from outside")


def exercise_cancel_hooks_run_once():
  turn, _conv, _events = _bound()
  ran = []
  turn.on_cancel(lambda: ran.append("a"))
  handle = turn.on_cancel(lambda: ran.append("released"))
  handle.remove()                      # its resource was released normally
  turn.request_cancel("stop")
  assert ran == ["a"]
  turn.request_cancel("stop")          # a second cancel runs nothing again
  assert ran == ["a"]
  handle.remove()                      # removing twice, or late, is harmless


def exercise_a_hook_registered_after_the_cancel_runs_at_once():
  turn, _conv, _events = _bound()
  turn.request_cancel("stop")
  ran = []
  turn.on_cancel(lambda: ran.append(threading.get_ident()))
  assert ran == [threading.get_ident()], "run in the registering thread"
  # A turn that is over is no place to wait either.
  closed, _conv, _events = _bound()
  closed.close(TurnOutcome(kind=KIND_FINISHED))
  closed.on_cancel(lambda: ran.append("closed"))
  assert ran[-1] == "closed"


def exercise_a_hook_registered_late_runs_outside_the_turns_lock():
  """As every hook does: one that waited for a thread which reads the turn
  would hold both of them up. The read is made on a thread of its own, because
  the lock is reentrant."""
  for end in (lambda turn: turn.request_cancel("stop"),
              lambda turn: turn.close(TurnOutcome(kind=KIND_FINISHED)),
              lambda turn: (turn.close(TurnOutcome(kind=KIND_FINISHED)),
                            turn.settle())):
    turn, _conv, _events = _bound()
    end(turn)
    seen = []
    turn.on_cancel(lambda: seen.append(_within(5, lambda: turn.state)))
    assert seen == [turn.state], (
      "the turn's lock was held across the hook", seen)


def exercise_a_hook_is_never_left_unrun_by_a_racing_cancel():
  """Rounds 0 and 1 force each order: a hook registered first is run by the
  canceller, one registered after the cancel by the thread that registers it.
  The rest race, and alternate which thread starts first."""
  for i in range(200):
    turn = Turn("c1")
    ran = []
    who = {}

    def register():
      who["register"] = threading.current_thread()
      turn.on_cancel(lambda: ran.append(threading.current_thread()))

    def cancel():
      who["cancel"] = threading.current_thread()
      turn.request_cancel("stop")

    pair = (register, cancel) if i % 2 == 0 else (cancel, register)
    _run_pair(*pair, in_turn=i < 2)
    if i < 2:
      assert ran == [who[("cancel", "register")[i]]], (i, ran, who)
    # Whichever won, the hook ran, and once.
    assert len(ran) == 1, (i, ran)


def exercise_a_raising_hook_does_not_stop_the_others():
  turn, _conv, _events = _bound()
  ran = []

  def bad():
    raise RuntimeError("hook")

  turn.on_cancel(bad)
  turn.on_cancel(lambda: ran.append("after"))
  turn.request_cancel("stop")
  assert ran == ["after"] and turn.state == CANCELLING


def exercise_a_cancel_reaches_children():
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  assert child.parent is parent
  ran = []
  child.on_cancel(lambda: ran.append("child hook"))
  parent.request_cancel("stop")
  assert child.state == CANCELLING and child.cancel.is_set()
  assert ran == ["child hook"]
  # A child made under a parent that is cancelling starts cancelled.
  late = Turn("c1", parent=parent)
  assert late.state == CANCELLING and late.cancel.is_set()
  late.on_cancel(lambda: ran.append("late"))
  assert ran[-1] == "late"


def _closed_with_its_parent(turn):
  """Whether ``turn`` was cancelled and closed because its parent ended."""
  out = turn.outcome
  return (turn.state in (CLOSED, SETTLED) and turn.cancel.is_set()
          and out.kind == KIND_ABANDONED and out.error == "parent")


def exercise_a_parents_close_abandons_its_open_child():
  parent, _conv, _events = _bound()
  child, conv, events = _bound(parent=parent)
  hooks = []
  child.on_cancel(lambda: hooks.append(child.state))
  waiting = child.open_interaction("r1", lambda: None)
  done = parent.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert (done.kind, done.error, done.driver_cancel) == (
    KIND_FINISHED, "", ""), done
  assert not parent.cancel.is_set(), "the parent itself was not cancelled"
  assert child.state == CLOSED, child.state
  assert _closed_with_its_parent(child), child.outcome
  assert child.outcome.driver_cancel == "parent"
  assert hooks == [CANCELLING], hooks
  assert waiting.cancelled(), "a waiter of the child was stranded"
  # Nothing the child's worker still does is published.
  ran = []
  assert child.publish(lambda: ran.append(1)) is False and ran == []
  assert child.emit("late") is False and events == []
  assert child.append(_text("assistant", "late")) is False
  assert len(conv.messages) == 1
  # Ending either of them again runs no hook a second time.
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  child.request_cancel("stop")
  assert hooks == [CANCELLING], hooks


def exercise_a_child_that_closed_first_keeps_its_outcome():
  parent = Turn("c1")
  closed = Turn("c1", parent=parent)
  settled = Turn("c1", parent=parent)
  first = closed.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  second = settled.close(TurnOutcome(kind="turn_cap"))
  settled.settle()
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  assert closed.outcome is first and settled.outcome is second, \
    "the child's own outcome was replaced"
  assert (first.kind, first.finish, first.error) == (
    KIND_FINISHED, "clean", "")
  assert second.kind == "turn_cap" and second.error == ""
  # Not asked for a cancel either: that would be a veto on what it froze.
  assert first.driver_cancel == "" and second.driver_cancel == "", \
    "a child that was over was asked for a cancel"
  assert not closed.cancel.is_set() and not settled.cancel.is_set()
  assert closed.state == CLOSED and settled.state == SETTLED


def exercise_a_parents_close_reaches_every_generation():
  parent = Turn("c1")
  children = [Turn("c1", parent=parent) for _ in range(2)]
  grandchildren = [Turn("c1", parent=child) for child in children]
  hooks = []
  for i, grandchild in enumerate(grandchildren):
    grandchild.on_cancel(lambda i=i: hooks.append(i))
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  for turn in children + grandchildren:
    assert _closed_with_its_parent(turn), turn.outcome
  assert hooks == [0, 1], hooks
  # Each has an outcome of its own: a veto on one must not show on another.
  outcomes = [id(turn.outcome) for turn in children + grandchildren]
  assert len(set(outcomes)) == 4


def _fails_to_close(turn, exc):
  """Have the close of ``turn`` raise ``exc``, as it takes its snapshot."""
  def snapshot(cut_off):
    raise exc

  turn.bind(snapshot=snapshot)


def exercise_a_child_that_fails_to_close_keeps_none_of_the_others_open():
  """Every child is tried, and then the first error reaches whoever closed the
  parent. The children that failed are closed as well, and the parent's own
  close is complete: its snapshot has a number and can be committed."""
  for bad in ((1,), (1, 2)):
    store = _Store()
    parent, conv, _events = _bound(store)
    children = [Turn(conv.meta.id, parent=parent) for _ in range(3)]
    errors = dict((i, RuntimeError("child %d" % i)) for i in bad)
    for i, exc in errors.items():
      _fails_to_close(children[i], exc)
    try:
      parent.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
    except RuntimeError as e:
      assert e is errors[1], (bad, "not the first error", e)
    else:
      raise AssertionError("nobody hears of a child that failed to close")
    for i, child in enumerate(children):
      assert child.cancel.is_set(), (bad, i, "not asked for a cancel")
      assert _closed_with_its_parent(child), (bad, i, child.state)
    assert parent.state == CLOSED, parent.state
    assert parent.outcome.kind == KIND_FINISHED, parent.outcome
    assert _within(5, parent.settle) == COMMITTED, (
      bad, parent.state, parent.settle_error)
    assert [saved[0] for saved in store.saved] == [store.floor], (
      "committed without the number of a close", store.saved, store.floor)


def exercise_a_settle_does_not_hang_when_the_close_of_a_child_is_cut_short():
  """Whatever ended it, an interrupt among others: the turn is closed, and
  settling it returns."""
  for exc in (KeyboardInterrupt(), RuntimeError("no snapshot")):
    parent = Turn("c1")
    _fails_to_close(Turn("c1", parent=parent), exc)
    try:
      parent.close(TurnOutcome(kind=KIND_FINISHED))
    except type(exc) as e:
      assert e is exc, repr(e)
    else:
      raise AssertionError("%r was swallowed" % exc)
    assert parent.state == CLOSED, parent.state
    assert _within(5, parent.settle) == NOT_APPLICABLE, (
      repr(exc), "the settle hangs")


def exercise_a_settle_waits_for_the_children_to_be_closed():
  """Another thread closed the parent and is closing its children: the final
  commit is not made until it is done. A second ``close`` does not wait; it
  returns with children still open."""
  store = _Store()
  parent, conv, _events = _bound(store)
  children = [Turn(conv.meta.id, parent=parent) for _ in range(2)]
  held = _held()
  children[0].on_cancel(held)
  states = []
  store.on_save = lambda: states.append([child.state for child in children])
  closer = threading.Thread(target=lambda: parent.close(
    TurnOutcome(kind=KIND_FINISHED)), daemon=True)
  closer.start()
  settled = []
  settler = threading.Thread(
    target=lambda: settled.append(parent.settle()), daemon=True)
  try:
    assert held.started.wait(5), "the first child was not cancelled"
    again = _within(5, lambda: parent.close(TurnOutcome(kind="crashed")))
    assert again is parent.outcome and again.kind == KIND_FINISHED, again
    assert [child.state for child in children] == [CANCELLING, RUNNING]
    settler.start()
    settler.join(0.1)
    assert settler.is_alive() and states == [], (
      "settled with a child still open", settled, states)
  finally:
    held.release.set()
  closer.join(5)
  settler.join(5)
  assert settled == [COMMITTED], settled
  assert states == [[CLOSED, CLOSED]], states


def exercise_a_child_is_made_in_the_state_its_parent_leaves_it():
  parent = Turn("c1")
  parent.request_cancel("stop")
  cancelled = Turn("c1", parent=parent)
  assert cancelled.outcome is None, "closed under a parent still cancelling"
  assert cancelled.state == CANCELLING and cancelled.cancel.is_set()
  # Closing it is still its maker's to do, with an outcome of its own.
  own = cancelled.close(TurnOutcome(kind="cancelled"))
  assert own.kind == "cancelled" and own.driver_cancel == "stop", own
  # Under a parent that is over it is closed before anyone can use it.
  parent.close(TurnOutcome(kind="cancelled"))
  born = [Turn("c1", parent=parent)]
  parent.settle()
  born.append(Turn("c1", parent=parent))
  for child in born:
    assert child.state == CLOSED, child.state
    assert _closed_with_its_parent(child), child.outcome
    assert child.outcome.driver_cancel == "parent", child.outcome
    ran = []
    child.on_cancel(lambda: ran.append("hook"))
    assert ran == ["hook"], "a hook registered on it runs at once"
    assert child.settle() == NOT_APPLICABLE


def exercise_a_child_made_as_its_parent_closes_is_never_left_running():
  """Rounds 0 and 1 force each order. The rest race, and alternate which
  thread starts first."""
  for i in range(202):
    parent = Turn("c1")
    made = []

    def make():
      made.append(Turn("c1", parent=parent))

    def close():
      parent.close(TurnOutcome(kind=KIND_FINISHED))

    pair = (make, close) if i % 2 == 0 else (close, make)
    _run_pair(*pair, in_turn=i < 2)
    assert _closed_with_its_parent(made[0]), (i, made[0].state)
    assert not parent.cancel.is_set() and parent.outcome.kind == KIND_FINISHED


def exercise_a_child_is_adopted_in_one_step():
  """A close that gets in as soon as the constructor lets go of the parent's
  lock finds the child there, whatever state the constructor read."""
  for end, state in (
      (lambda turn: turn.close(TurnOutcome(kind=KIND_FINISHED)), CLOSED),
      (lambda turn: turn.request_cancel("stop"), CANCELLING)):
    parent = Turn("c1")
    parent._lock = gap = _LockWithAGap(parent._lock, lambda: end(parent))
    child = Turn("c1", parent=parent)
    assert gap.ran and parent.state == state
    assert child.state == state, "the child was left %s" % child.state


def exercise_an_abandoned_parent_abandons_its_child():
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  out = parent.abandon("timeout")
  assert (out.kind, out.error, out.driver_cancel) == (
    KIND_ABANDONED, "timeout", "timeout"), out
  assert _closed_with_its_parent(child), child.outcome
  assert child.outcome.driver_cancel == "timeout", "the first reason is kept"
  try:
    Turn("c1").abandon("parent")
  except ValueError as e:
    assert "timeout" in str(e)
  else:
    raise AssertionError("a driver abandoned a turn for its parent")


def exercise_orphaned_says_whether_the_parent_is_over():
  assert not Turn("c1").orphaned, "it has no parent"
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  assert child.orphaned is False
  parent.request_cancel("stop")
  assert child.orphaned is False, "a cancelling parent still takes a record"
  # What the child itself did says nothing about its parent.
  child.close(TurnOutcome(kind="cancelled"))
  assert child.orphaned is False
  parent.close(TurnOutcome(kind="cancelled"))
  assert child.orphaned is True, "its parent is closed"
  assert not parent.orphaned
  parent.settle()
  assert child.orphaned is True, "its parent is settled"


def _within(seconds, fn):
  """What ``fn()`` returns, run on a daemon thread; ``None`` if it is still
  waiting after ``seconds``."""
  got = []
  thread = threading.Thread(target=lambda: got.append(fn()), daemon=True)
  thread.start()
  thread.join(seconds)
  return got[0] if got else None


def exercise_a_parent_and_a_child_never_hold_both_locks():
  """While a parent ends with a child still open, another thread can read
  either of them from a cancel hook of the other. The reads are made on a
  thread of their own, because a turn's lock is reentrant."""
  for end, over in (
      (lambda turn: turn.close(TurnOutcome(kind=KIND_FINISHED)), CLOSED),
      (lambda turn: turn.abandon("close"), CANCELLING)):
    parent = Turn("c1")
    child = Turn("c1", parent=parent)
    seen = []

    def read(who, turn):
      seen.append((who, _within(5, lambda: turn.state)))

    parent.on_cancel(lambda: read("child", child))
    child.on_cancel(lambda: read("parent", parent))
    child.on_cancel(lambda: read("itself", child))
    ended = _within(30, lambda: end(parent))
    assert ended is not None, "the parent never finished ending"
    expected = [("parent", over), ("itself", CANCELLING)]
    if over == CANCELLING:             # a close alone runs no hook of its own
      expected.insert(0, ("child", RUNNING))
    assert seen == expected, seen
    assert _closed_with_its_parent(child)
  # A child that waits for its parent's lock does not hold its own.
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  inside, release = threading.Event(), threading.Event()
  holder = threading.Thread(target=lambda: parent.publish(
    lambda: (inside.set(), release.wait(30))), daemon=True)
  holder.start()
  assert inside.wait(5)
  answers = []
  reader = threading.Thread(
    target=lambda: answers.append(child.orphaned), daemon=True)
  reader.start()
  reader.join(0.1)
  assert reader.is_alive(), "it was to wait for the parent's lock"
  try:
    assert _within(5, lambda: child.state) == RUNNING, "the child was locked"
  finally:
    release.set()
  reader.join(5)
  holder.join(5)
  assert answers == [False]


def exercise_a_turn_names_the_agents_of_its_open_children():
  """Those of the children that run or are being cancelled, and of theirs, at
  any depth. One that is still being built has no agent yet, and one that is
  over counts no more."""
  parent = Turn("c1")
  parent.bind(agent="parent")
  assert parent.agents_of_open_children() == []
  first = Turn("c1", parent=parent)
  second = Turn("c1", parent=parent)
  assert parent.agents_of_open_children() == [], "they are still built"
  second.bind(agent="second")
  assert parent.agents_of_open_children() == ["second"]
  first.bind(agent="first")
  below = Turn("c1", parent=first)
  below.bind(agent="below")
  lowest = Turn("c1", parent=below)
  lowest.bind(agent="lowest")
  everyone = ["below", "first", "lowest", "second"]
  assert sorted(parent.agents_of_open_children()) == everyone, (
    parent.agents_of_open_children())
  assert sorted(first.agents_of_open_children()) == ["below", "lowest"]
  assert lowest.agents_of_open_children() == []
  parent.request_cancel("stop")
  assert below.state == CANCELLING
  assert sorted(parent.agents_of_open_children()) == everyone, (
    parent.agents_of_open_children())
  below.close(TurnOutcome(kind=KIND_FINISHED))
  assert sorted(parent.agents_of_open_children()) == ["first", "second"], (
    parent.agents_of_open_children())
  first.close(TurnOutcome(kind=KIND_FINISHED))
  first.settle()
  assert parent.agents_of_open_children() == ["second"]
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  assert parent.agents_of_open_children() == []


def exercise_the_agents_of_the_children_are_read_under_one_lock_at_a_time():
  """Who asks waits for the lock of a turn that is busy, and holds up neither
  its parent nor its children meanwhile."""
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  below = Turn("c1", parent=child)
  child.bind(agent="child")
  below.bind(agent="below")
  for busy, others in ((child, (parent, below)), (below, (parent, child))):
    inside, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=lambda: busy.publish(
      lambda: (inside.set(), release.wait(30))), daemon=True)
    holder.start()
    assert inside.wait(5)
    answers = []
    reader = threading.Thread(
      target=lambda: answers.append(parent.agents_of_open_children()),
      daemon=True)
    reader.start()
    try:
      reader.join(0.1)
      assert reader.is_alive(), "it was to wait for the busy turn's lock"
      for turn in others:
        assert _within(5, lambda: turn.state) == RUNNING, "it was locked"
    finally:
      release.set()
    reader.join(5)
    holder.join(5)
    assert [sorted(answer) for answer in answers] == [["below", "child"]], (
      answers)


def exercise_a_hurry_calls_what_waits_for_the_sub_agents():
  """What a wait has registered, for as long as it is registered, and nothing
  else. The caller hears whether there was such a wait. The turn stays as it
  is, running or cancelling."""
  for cancelled in (False, True):
    turn, _conv, _events = _bound()
    ran = []
    turn.on_cancel(lambda: ran.append("cancel"))
    if cancelled:
      turn.request_cancel("stop")
      del ran[:]
    first = turn.on_hurry(lambda: ran.append("first"))
    second = turn.on_hurry(lambda: ran.append("second"))
    assert ran == [], ran
    assert turn.hurry() is True and ran == ["first", "second"], ran
    first.remove()                     # that wait is over
    first.remove()                     # removing twice is harmless
    assert turn.hurry() is True, "the second still waits"
    assert ran == ["first", "second", "second"], ran
    second.remove()
    assert turn.hurry() is False and len(ran) == 3, ran
    assert (turn.state, turn.cancel_reasons, turn.cancel.is_set()) == (
      (CANCELLING, ("stop",), True) if cancelled else (RUNNING, (), False)), (
      turn.state, turn.cancel_reasons, turn.cancel.is_set())
    assert turn.outcome is None, turn.outcome


def exercise_only_a_hurry_calls_what_waits_for_the_sub_agents():
  """No cancel does, nor the close of the turn: a turn that is stopped waits
  for its children. A wait that a turn leaves behind when it is given up on can
  still be ended."""
  turn, _conv, _events = _bound()
  ran = []
  handle = turn.on_hurry(lambda: ran.append(turn.state))
  turn.request_cancel("stop")
  turn.request_cancel("close")
  turn.abandon("close")
  turn.settle()
  assert ran == [], ran
  assert turn.hurry() is True and ran == [SETTLED], ran
  handle.remove()
  assert turn.hurry() is False and ran == [SETTLED], ran


def exercise_a_wait_that_begins_on_a_hurried_turn_is_called_at_once():
  """In the thread that registers it, outside the turn's lock, whether or not
  anything was registered as the turn was hurried. It is registered all the
  same: a hurry that comes while that wait still winds up hears of it."""
  for with_another in (False, True):
    turn, _conv, _events = _bound()
    other = turn.on_hurry(lambda: None)
    if not with_another:
      other.remove()
    assert turn.hurry() is with_another
    other.remove()
    ran = []
    handle = turn.on_hurry(lambda: ran.append(
      (threading.get_ident(), _within(5, lambda: turn.state))))
    assert ran == [(threading.get_ident(), RUNNING)], (
      "it was not called, or with the turn's lock held", ran)
    assert turn.hurry() is True and len(ran) == 2, ran
    handle.remove()
    assert turn.hurry() is False and len(ran) == 2, ran


def exercise_a_wait_is_never_left_out_by_a_racing_hurry():
  """Rounds 0 and 1 force each order: a wait registered first is ended by who
  hurries the turn, one registered after that by its own thread. The rest race,
  and alternate which thread starts first."""
  for i in range(200):
    turn = Turn("c1")
    ran, who, found = [], {}, []

    def register():
      who["register"] = threading.current_thread()
      turn.on_hurry(lambda: ran.append(threading.current_thread()))

    def hurry():
      who["hurry"] = threading.current_thread()
      found.append(turn.hurry())

    pair = (register, hurry) if i % 2 == 0 else (hurry, register)
    _run_pair(*pair, in_turn=i < 2)
    if i < 2:
      assert ran == [who[("hurry", "register")[i]]], (i, ran, who)
    # Whichever won, it was called, and once; and only one that was there
    # counts.
    assert len(ran) == 1, (i, ran)
    assert found == [ran[0] is who["hurry"]], (i, found, ran, who)


def exercise_a_hurry_reaches_the_open_children_at_any_depth():
  """Not one that is over. One that raises keeps none of the others from being
  called, and a wait of any of them is one that the caller hears of."""
  parent = Turn("c1")
  first, second, over = [Turn("c1", parent=parent) for _ in range(3)]
  below = Turn("c1", parent=second)
  ran, handles = [], {}

  def waits(name, turn):
    def called():
      ran.append(name)
      raise RuntimeError("the wait of " + name)
    handles[name] = turn.on_hurry(called)

  waits("over", over)
  over.close(TurnOutcome(kind=KIND_FINISHED))
  assert parent.hurry() is False and ran == [], ran

  parent = Turn("c1")                  # that no hurry has reached yet
  first, second = Turn("c1", parent=parent), Turn("c1", parent=parent)
  below = Turn("c1", parent=second)
  turns = [("parent", parent), ("first", first), ("second", second),
           ("below", below)]
  for name, turn in turns:
    waits(name, turn)
  parent.request_cancel("stop")        # a child is open while it is cancelling
  assert parent.hurry() is True
  assert ran == ["parent", "first", "second", "below"], ran
  assert [turn.state for _name, turn in turns] == 4 * [CANCELLING], turns
  for name in ("parent", "first", "second"):
    handles[name].remove()
  del ran[:]
  assert parent.hurry() is True and ran == ["below"], ran
  handles["below"].remove()
  assert parent.hurry() is False and ran == ["below"], ran


def exercise_a_hurry_answers_for_a_wait_that_is_over_at_once():
  """The wait ends, and takes its function off, before the hurry returns. It was
  there as the turn was hurried, which is what the caller asks. Nor is another
  one passed over for it, on the turn or on a child."""
  for on_child in (False, True):
    for count in (1, 2):
      parent = Turn("c1")
      child = Turn("c1", parent=parent)
      ran = []

      def waits(number, turn):
        def over():
          ran.append(number)
          handle.remove()
        handle = turn.on_hurry(over)

      for number in range(count):
        waits(number, child if on_child else parent)
      assert parent.hurry() is True, (on_child, count, "it was not told")
      assert ran == list(range(count)), (on_child, ran, "one was passed over")
      assert parent.hurry() is False and len(ran) == count, (on_child, ran)


def exercise_a_child_of_a_hurried_turn_is_hurried_as_well():
  """A wait of the child's that begins after the hurry is called at once, as
  one of the turn's own is."""
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  assert parent.hurry() is False
  ran = []
  child.on_hurry(lambda: ran.append("child"))
  assert ran == ["child"], ran


def exercise_a_hurry_runs_outside_the_turns_locks():
  """The turn can be cancelled, closed or given up on by another thread while a
  hurry is at work in it, and in a child of it, and they do not hold each other
  up."""
  for end, state in (
      (lambda turn: turn.request_cancel("close"), CANCELLING),
      (lambda turn: turn.close(TurnOutcome(kind=KIND_FINISHED)), CLOSED),
      (lambda turn: turn.abandon("close"), CLOSED)):
    parent = Turn("c1")
    child = Turn("c1", parent=parent)
    seen = []

    def ends(who):
      seen.append((who, _within(5, lambda: (end(parent), parent.state)[1])))

    parent.on_hurry(lambda: ends("parent"))
    child.on_hurry(lambda: ends("child"))
    assert _within(30, parent.hurry) is True, "the hurry did not return"
    # A child whose parent was closed meanwhile is over, and is not called.
    expected = [("parent", state)]
    if state == CANCELLING:
      expected.append(("child", state))
    assert seen == expected, seen
  # It waits for the lock of a turn that is busy, and holds no other then.
  parent = Turn("c1")
  child = Turn("c1", parent=parent)
  below = Turn("c1", parent=child)
  for busy, others in ((child, (parent, below)), (below, (parent, child))):
    inside, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=lambda: busy.publish(
      lambda: (inside.set(), release.wait(30))), daemon=True)
    holder.start()
    assert inside.wait(5)
    answers = []
    hurrying = threading.Thread(
      target=lambda: answers.append(parent.hurry()), daemon=True)
    hurrying.start()
    try:
      hurrying.join(0.1)
      assert hurrying.is_alive(), "it was to wait for the busy turn's lock"
      for turn in others:
        assert _within(5, lambda: turn.state) == RUNNING, "it was locked"
    finally:
      release.set()
    hurrying.join(5)
    holder.join(5)
    assert answers == [False], answers


def exercise_a_turn_is_bound_in_one_step():
  """A child is bound after its parent can already close it. A close sees
  all of the binding or none: with part of it, the close of a turn that
  commits nothing would reserve the number of a snapshot."""
  turn, conv, _events = _bound()
  inside, release = threading.Event(), threading.Event()
  holder = threading.Thread(target=lambda: turn.publish(
    lambda: (inside.set(), release.wait(30))), daemon=True)
  holder.start()
  assert inside.wait(5)
  other = Conversation.new("p", "m")
  store = _Store()
  binder = threading.Thread(target=lambda: turn.bind(
    conversation=other, storage=store, committable=False), daemon=True)
  binder.start()
  binder.join(0.1)
  try:
    assert binder.is_alive(), "bound while another thread held the turn"
    assert turn._conv is conv and turn._storage is None
  finally:
    release.set()
  binder.join(5)
  holder.join(5)
  assert turn._conv is other and turn._storage is store
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert store.issued == 0 and turn.settle() == NOT_APPLICABLE


def exercise_events_and_appends_pass_while_running_and_cancelling():
  turn, conv, events = _bound()
  assert turn.emit("e1") is True
  assert turn.append(_text("assistant", "one")) is True
  turn.request_cancel("stop")
  assert turn.emit("e2") is True
  assert turn.append(_text("assistant", "two")) is True
  assert events == ["e1", "e2"]
  assert [m.content[0].data["text"] for m in conv.messages] == [
    "hello", "one", "two"]
  seen = []
  assert turn.publish(lambda: seen.append(turn.state)) is True
  assert seen == [CANCELLING]


def exercise_after_closed_an_event_is_not_delivered():
  turn, _conv, events = _bound()
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.emit("late") is False
  assert events == []
  turn.settle()
  assert turn.emit("later") is False and events == []


def exercise_after_closed_an_append_changes_nothing():
  turn, conv, _events = _bound()
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.append(_text("assistant", "late")) is False
  assert len(conv.messages) == 1
  ran = []
  assert turn.publish(lambda: ran.append(1)) is False
  assert ran == []


def exercise_after_closed_an_autosave_writes_nothing():
  store = _Store()
  turn, _conv, _events = _bound(store)
  assert turn.save_snapshot() is True
  assert len(store.saved) == 1 and store.saved[0][2] is False, \
    "an autosave does not rebuild the index"
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.save_snapshot() is False
  assert len(store.saved) == 1


def exercise_an_autosave_numbered_before_a_close_is_below_the_floor():
  """The number is taken before the state is checked. A close that slips in
  after the check has passed therefore always holds the higher number, and
  storage refuses the older save at its replace."""
  store = _Store()
  turn, _conv, _events = _bound(store)
  numbers = []
  # A close lands just after the autosave's number was issued.
  store.on_issue = lambda n: (numbers.append(n),
                              turn.close(TurnOutcome(kind=KIND_FINISHED)))
  assert turn.save_snapshot() is False, "the turn was closed under it"
  assert store.saved == []
  assert numbers == [1] and store.floor == 2, (numbers, store.floor)


def exercise_close_freezes_the_outcome_and_the_snapshot_once():
  store = _Store()
  turn, conv, _events = _bound(store)
  reply = _text("assistant", "partial")
  turn.bind(snapshot=lambda cut_off: Conversation(
    meta=conv.meta, messages=list(conv.messages) + [reply]))
  first = turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean", rounds=2))
  second = turn.close(TurnOutcome(kind="crashed"))
  assert first is second and first.kind == KIND_FINISHED and first.rounds == 2
  # What the conversation becomes afterward is not what is committed.
  conv.messages.append(_text("user", "a later turn"))
  assert turn.settle() == COMMITTED
  assert store.saved == [(1, ["hello", "partial"], True, None)], store.saved
  # Settled once: a second call commits nothing again.
  assert turn.settle() == COMMITTED
  assert len(store.saved) == 1


def exercise_a_turn_whose_snapshot_fails_is_closed_all_the_same():
  """The caller gets the error, and the turn is over: its waiters are
  released, its children closed, its outcome can be taken, and its commit
  reports what went wrong. Left open, it would keep the agent for good."""
  for exc, text in ((RuntimeError("no snapshot"), "no snapshot"),
                    (KeyboardInterrupt(), "KeyboardInterrupt")):
    store = _Store()
    turn, conv, events = _bound(store)
    child = Turn(conv.meta.id, parent=turn)
    waiting = turn.open_interaction("r1", lambda: None, note="echo")
    _fails_to_close(turn, exc)
    outcome = TurnOutcome(kind=KIND_FINISHED, finish="clean")
    try:
      turn.close(outcome)
    except type(exc) as e:
      assert e is exc, repr(e)
    else:
      raise AssertionError("%r was swallowed" % exc)
    assert turn.state == CLOSED and turn.outcome is outcome, turn.state
    assert waiting.cancelled(), "a waiter was stranded"
    assert turn.interaction_note("r1") is None
    assert _closed_with_its_parent(child), child.state
    # It is over for the worker too, and closing it again changes nothing.
    assert turn.emit("late") is False and events == []
    assert turn.append(_text("assistant", "late")) is False
    assert turn.save_snapshot() is False
    assert turn.close(TurnOutcome(kind="crashed")) is outcome
    assert _within(5, turn.settle) == FAILED, turn.settle_result
    assert turn.settle_error == text, turn.settle_error
    assert store.saved == [], "something was committed"
    assert turn.take_disposition() is outcome


def exercise_a_failed_snapshot_that_nobody_wanted_is_no_failed_commit():
  """A turn with nothing to commit has lost nothing."""
  for what in ({"storage": None}, {"committable": False},
               {"lease": _Unwritable()}):
    turn, _conv, _events = _bound(_Store())
    turn.bind(**what)
    _fails_to_close(turn, RuntimeError("no snapshot"))
    try:
      turn.close(TurnOutcome(kind=KIND_FINISHED))
    except RuntimeError:
      pass
    assert turn.settle() == NOT_APPLICABLE, (what, turn.settle_result)
    assert turn.settle_error == "", (what, turn.settle_error)


def exercise_an_outcome_is_not_handed_out_before_the_turn_is_closed():
  turn, conv, _events = _bound()
  taken = [turn.take_disposition()]
  turn.request_cancel("stop")
  taken.append(turn.take_disposition())

  def snapshot(cut_off):
    taken.append(turn.take_disposition())    # the close has begun
    return Conversation(meta=conv.meta, messages=list(conv.messages))

  turn.bind(snapshot=snapshot)
  outcome = turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert taken == [None, None, None], taken
  assert turn.take_disposition() is outcome, "it was taken too early"
  assert turn.take_disposition() is None


def exercise_an_abandonment_whose_snapshot_fails_returns_its_outcome():
  """A driver that gives up on a worker goes on to settle the turn, and learns
  there that nothing could be saved: ``abandon`` does not raise for that. The
  failed close of a child it does raise, and an interrupt."""
  def abandoned(own=None, childs=None):
    turn, conv, _events = _bound(_Store())
    child = Turn(conv.meta.id, parent=turn)
    waiting = turn.open_interaction("r1", lambda: None)
    if own is not None:
      _fails_to_close(turn, own)
    if childs is not None:
      _fails_to_close(child, childs)
    raised = None
    try:
      out = turn.abandon("close")
    except BaseException as exc:
      raised = exc
    else:
      assert out is turn.outcome, out
    out = turn.outcome
    assert turn.state == CLOSED and waiting.cancelled(), turn.state
    assert (out.kind, out.error, out.driver_cancel) == (
      KIND_ABANDONED, "close", "close"), out
    assert _closed_with_its_parent(child), child.state
    result = _within(5, turn.settle)
    return raised, result, turn.settle_error

  own, childs = RuntimeError("no snapshot"), RuntimeError("the child's")
  interrupt = KeyboardInterrupt()
  assert abandoned(own=own) == (None, FAILED, "no snapshot")
  assert abandoned(childs=childs) == (childs, COMMITTED, "")
  assert abandoned(own=own, childs=childs) == (childs, FAILED, "no snapshot")
  assert abandoned(own=interrupt) == (interrupt, FAILED, "KeyboardInterrupt")


def exercise_settle_needs_a_closed_turn():
  turn, _conv, _events = _bound(_Store())
  try:
    turn.settle()
  except RuntimeError as e:
    assert "closed" in str(e)
  else:
    raise AssertionError("a running turn was settled")


def exercise_the_three_results_of_settling():
  # Nothing to commit: no storage.
  turn, _conv, _events = _bound()
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.settle() == NOT_APPLICABLE
  # Nothing to commit: the turn was bound as one that owns no transcript.
  store = _Store()
  turn, _conv, _events = _bound(store)
  turn.bind(committable=False)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.settle() == NOT_APPLICABLE and store.saved == []
  # The commit was tried and did not succeed.
  store = _Store()
  store.raises = OSError("disk full")
  turn, _conv, _events = _bound(store)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.settle() == FAILED
  assert "disk full" in turn.settle_error
  # Refused for want of a live lease.
  store = _Store()
  store.result = SAVE_REFUSED
  turn, _conv, _events = _bound(store)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.settle() == FAILED and turn.settle_error
  # A newer snapshot of the conversation is already on disk: persisted.
  store = _Store()
  store.result = SAVE_SUPERSEDED
  turn, _conv, _events = _bound(store)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert turn.settle() == COMMITTED


def exercise_the_commit_presents_the_lease():
  store = _Store()
  lease = object()
  turn, _conv, _events = _bound(store, lease=lease)
  turn.save_snapshot()
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  turn.settle()
  assert [s[3] for s in store.saved] == [lease, lease]


def exercise_a_close_presents_the_lease():
  """It reserves the number of the commit, and only the holder of the
  conversation may: the one that the turn was made for."""
  store = _Store()
  lease = object()
  turn, conv, _events = _bound(store, lease=lease)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  assert store.closed == [(conv.meta.id, lease)], store.closed
  turn.close(TurnOutcome(kind="crashed"))
  turn.settle()
  assert len(store.closed) == 1, store.closed


def exercise_a_refused_commit_says_why_it_was_refused():
  """Storage knows why it refused the commit, and what it says of it goes to
  the user. The turn adds nothing: what to do next is for the driver, which
  can be a run with no window."""
  from qttbx.widgets.chat.agent.storage import SaveRefused

  def refused(result):
    store = _Store()
    store.result = result
    turn, _conv, _events = _bound(store)
    turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
    assert turn.settle() == FAILED, turn.settle_result
    return turn.settle_error

  for why in ("another phenix.agent saved it", "its files cannot be read"):
    assert refused(SaveRefused(why)) == why
  assert refused(SAVE_REFUSED), "a failed commit with no reason"


def exercise_a_commit_that_is_refused_in_passing_is_tried_once_more():
  """Storage refuses a save as well if it cannot read the marker, or the files,
  just then. That can be over at once, and a run with no window makes no later
  save that would make up for it. So the commit is tried once more, with the
  same snapshot and its number, and goes by what it is told then. A refusal that
  lasts is taken the first time."""
  from qttbx.widgets.chat.agent.storage import SaveRefused
  passes = SaveRefused("the files cannot be read", passing=True)
  lasts = SaveRefused("somebody else has the conversation")
  for answers, tries, result, error in (
      ([passes, SAVE_WRITTEN], 2, COMMITTED, ""),
      ([passes, SAVE_SUPERSEDED], 2, COMMITTED, ""),
      ([passes, lasts], 2, FAILED, lasts.reason),
      ([passes, passes, SAVE_WRITTEN], 2, FAILED, passes.reason),
      ([passes, OSError("disk full")], 2, FAILED, "disk full"),
      ([lasts, SAVE_WRITTEN], 1, FAILED, lasts.reason)):
    store, tried = _Store(), []

    def answer():
      tried.append(1)
      store.result = answers[len(tried) - 1]
      if isinstance(store.result, Exception):
        raise store.result

    store.on_save = answer
    turn, _conv, _events = _bound(store, lease=object())
    turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
    assert turn.settle() == result, (tries, result, turn.settle_result)
    assert turn.settle_error == error, (error, turn.settle_error)
    assert len(tried) == tries, (tries, tried)
    assert all(saved == store.saved[0] for saved in store.saved), store.saved
    assert store.saved[0][0] == store.issued == 1, (
      store.saved, "the number of the close")


class _Unwritable:
  """The lease of a conversation whose directory could not be written."""

  def __init__(self):
    self.unwritable = True


def exercise_a_turn_whose_directory_cannot_be_written_saves_nothing():
  """The lease says the directory cannot be written, a case the program
  runs in. Storage is asked each time whether that is still so. If it is, the
  turn has nothing to commit and tries no save: there is no failure to show,
  once for each autosave and once more at the end."""
  store = _Store()
  tried = []
  store.on_save = lambda: tried.append(1)
  store.raises = OSError(13, "Permission denied")   # what a try would get
  lease = _Unwritable()
  turn, _conv, _events = _bound(store, lease=lease)
  assert turn.save_snapshot() is False
  assert store.asked == [lease], store.asked
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.settle() == NOT_APPLICABLE
  assert turn.settle_error == "", turn.settle_error
  assert tried == [], "a save was tried"
  assert store.asked == [lease, lease], "the directory may be well by now"


def exercise_a_turn_whose_directory_can_be_written_again_is_saved():
  """The turn began where nothing could be written. From when that is over its
  autosaves are written, and so is its commit, also if that is the first one
  to find out."""
  for again_at in ("an autosave", "the commit"):
    store = _Store()
    lease = _Unwritable()
    turn, _conv, _events = _bound(store, lease=lease)
    assert turn.save_snapshot() is False and store.saved == []
    turn.append(_text("assistant", "all"))
    if again_at == "an autosave":
      store.writable = True
      assert turn.save_snapshot() is True
      assert store.saved[0][1] == ["hello", "all"]
    turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
    store.writable = True
    assert turn.settle() == COMMITTED, (again_at, turn.settle_error)
    assert store.saved[-1][1:] == (["hello", "all"], True, lease), again_at
    # Storage is asked while the lease says so, and not once more.
    assert len(store.asked) == 2, (again_at, store.asked)
  # An answer that cannot be had is a failed commit. The turn is settled, and
  # its worker returns.
  store = _Store()

  def broken():
    raise RuntimeError("no answer")

  store.on_ask = broken
  turn, _conv, _events = _bound(store, lease=_Unwritable())
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.settle() == FAILED and turn.settle_error == "no answer"


def exercise_the_turns_lock_is_not_held_across_a_save():
  """Nor while storage is asked whether the directory can be written, which
  tries it."""
  store = _Store()
  store.writable = True
  lease = _Unwritable()
  turn, _conv, _events = _bound(store, lease=lease)
  seen = []

  def from_another_thread():
    t = threading.Thread(target=lambda: seen.append(turn.state))
    t.start()
    t.join(5)
    assert not t.is_alive(), "the turn's lock was held across the save"

  store.on_save = store.on_ask = from_another_thread
  assert turn.save_snapshot() is True
  lease.unwritable = True               # to be asked about it at the commit
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  turn.settle()
  assert seen == [RUNNING, RUNNING, CLOSED, CLOSED], seen


def exercise_a_cancel_after_closure_is_a_veto():
  turn, _conv, _events = _bound(_Store())
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  turn.request_cancel("stop")
  assert turn.state == CLOSED
  assert turn.outcome.kind == KIND_FINISHED and turn.outcome.finish == "clean"
  assert turn.outcome.driver_cancel == "stop"
  # Settled, disposition not yet taken: still recorded.
  late, _conv, _events = _bound(_Store())
  late.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  late.settle()
  late.request_cancel("close")
  assert late.outcome.driver_cancel == "close"
  # The owner reads the outcome once; after that a cancel records nothing.
  quiet, _conv, _events = _bound(_Store())
  quiet.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  quiet.settle()
  taken = quiet.take_disposition()
  assert taken is quiet.outcome and taken.driver_cancel == ""
  assert quiet.take_disposition() is None, "one owner, once"
  quiet.request_cancel("stop")
  assert quiet.outcome.driver_cancel == ""


def exercise_abandon_closes_a_turn_whose_worker_has_not_returned():
  store = _Store()
  turn, conv, _events = _bound(store)
  reply = _text("assistant", "partial")
  cut = []

  def snapshot(cut_off):
    cut.append(cut_off)
    return Conversation(meta=conv.meta, messages=list(conv.messages) + [reply])

  turn.bind(snapshot=snapshot)
  out = turn.abandon("timeout")
  assert out.kind == KIND_ABANDONED and out.error == "timeout"
  assert out.driver_cancel == "timeout"
  assert turn.state == CLOSED and turn.cancel.is_set()
  assert cut == [True], "the frozen reply is marked as cut off"
  assert turn.settle() == COMMITTED
  assert store.saved[0][1] == ["hello", "partial"]
  # The worker comes back and finds its turn closed.
  assert turn.append(_text("assistant", "late")) is False
  assert turn.close(TurnOutcome(kind=KIND_FINISHED)) is out
  try:
    Turn("c1").abandon("because")
  except ValueError as e:
    assert "timeout" in str(e)
  else:
    raise AssertionError("an unknown reason was accepted")


def exercise_abandon_on_a_closed_turn_keeps_the_frozen_outcome():
  turn, _conv, _events = _bound(_Store())
  done = turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  assert turn.abandon("close") is done
  assert turn.outcome.kind == KIND_FINISHED
  assert turn.outcome.driver_cancel == "close", "kept as a veto"


def exercise_the_resume_id_is_decided_at_the_commit():
  """One place decides what the conversation records as its resume id: the
  commit. ``resume_point`` is ``None`` (leave it) or a one-item tuple (set it
  to that item, ``None`` included). An abandoned turn clears the id whatever
  the turn was told."""
  def settled(point, abandon=False):
    store = _Store()
    turn, conv, _events = _bound(store)
    conv.meta.agent_session_id = "old"
    turn.resume_point = point
    if abandon:
      turn.abandon("timeout")
    else:
      turn.close(TurnOutcome(kind=KIND_FINISHED))
    assert conv.meta.agent_session_id == "old", "decided before the commit"
    turn.settle()
    return conv.meta.agent_session_id

  assert Turn("c").resume_point is None
  assert settled(None) == "old"
  assert settled(("new",)) == "new"
  assert settled((None,)) is None
  assert settled(("new",), abandon=True) is None
  assert settled(None, abandon=True) is None


def exercise_an_interaction_is_registered_and_delivered_in_one_step():
  """Registration and delivery of a card are one critical section under the
  turn's lock, so a cancel cannot fall between them and strand a card it
  already swept past."""
  turn = Turn("c1")
  blocked = []
  started = threading.Event()

  def cancel():
    started.set()
    turn.request_cancel("stop")

  def emit():
    canceller = threading.Thread(target=cancel)
    canceller.start()
    assert started.wait(5), "the canceller never ran"
    canceller.join(0.2)
    blocked.append(canceller.is_alive())
    emit.thread = canceller

  future = turn.open_interaction("r1", emit)
  emit.thread.join(5)
  assert blocked == [True], "a cancel ran between registration and delivery"
  assert future.cancelled(), \
    "the card was on screen; after the cancel it is dead"
  assert turn.resolve_interaction("r1", "approve") is False


def exercise_a_response_resolves_the_interaction_that_asked():
  turn = Turn("c1")
  shown = []
  future = turn.open_interaction("r1", lambda: shown.append("r1"), note="echo")
  assert shown == ["r1"] and not future.done()
  assert turn.owns_interaction("r1") and not turn.owns_interaction("nope")
  assert turn.interaction_note("r1") == "echo"
  assert turn.resolve_interaction("nope", "x") is False
  assert turn.resolve_interaction("r1", "approve") is True
  assert future.result(timeout=1) == "approve"
  assert turn.resolve_interaction("r1", "again") is False, "answered once"
  assert not turn.owns_interaction("r1")


def exercise_a_cancelling_turn_refuses_new_interactions():
  turn = Turn("c1")
  turn.request_cancel("stop")
  shown = []
  future = turn.open_interaction("r1", lambda: shown.append(1))
  assert future.cancelled() and shown == [], "a card after the cancel"
  assert not turn.owns_interaction("r1")
  closed = Turn("c1")
  closed.close(TurnOutcome(kind=KIND_FINISHED))
  future = closed.open_interaction("r2", lambda: shown.append(2))
  assert future.cancelled() and shown == []


def exercise_a_cancel_wakes_every_waiter_and_a_close_strands_none():
  turn = Turn("c1")
  woke = []

  def park(request_id):
    future = turn.open_interaction(request_id, lambda: None)
    try:
      future.result(timeout=10)
      woke.append("resolved")
    except concurrent.futures.CancelledError:
      woke.append("cancelled")

  threads = [threading.Thread(target=park, args=("r%d" % i,)) for i in (1, 2)]
  for t in threads:
    t.start()
  deadline = time.monotonic() + 5
  while not (turn.owns_interaction("r1") and turn.owns_interaction("r2")):
    assert time.monotonic() < deadline, "the interactions were never opened"
    time.sleep(0.005)
  turn.request_cancel("stop")
  for t in threads:
    t.join(5)
    assert not t.is_alive(), "a waiter was stranded by the cancel"
  assert woke == ["cancelled", "cancelled"]
  # A turn that closes with an interaction still open leaves nobody waiting.
  other = Turn("c1")
  future = other.open_interaction("r3", lambda: None)
  other.close(TurnOutcome(kind=KIND_FINISHED))
  assert future.cancelled()


def exercise_a_late_response_is_dropped_but_a_racing_click_still_has_its_note():
  """Two behaviors that are kept. A click that races a cancel, on a card
  issued before it, can still record "always allow": the turn is cancelling,
  not over, and the note is still read. A click on a card whose turn is
  closed records nothing."""
  turn = Turn("c1")
  turn.open_interaction("r1", lambda: None, note="echo")
  turn.request_cancel("stop")
  assert turn.interaction_note("r1") == "echo", "lost to the racing cancel"
  assert turn.resolve_interaction("r1", "approve") is False
  turn.close(TurnOutcome(kind="cancelled"))
  assert turn.interaction_note("r1") is None, "a closed turn's card recorded"
  assert turn.resolve_interaction("r1", "approve") is False


def _run_pair(first, second, in_turn):
  """Run two functions, each in its own thread: one after the other when
  ``in_turn`` is true, at once otherwise."""
  start = threading.Barrier(2)

  def released(fn):
    start.wait()
    fn()

  if in_turn:
    threads = [threading.Thread(target=fn, daemon=True)
               for fn in (first, second)]
  else:
    threads = [threading.Thread(target=released, args=(fn,), daemon=True)
               for fn in (first, second)]
  for t in threads:
    t.start()
    if in_turn:
      t.join(5)
  for t in threads:
    t.join(5)
    assert not t.is_alive()


def exercise_registration_and_cancellation_race_without_stranding_anyone():
  """Rounds 0 and 1 force each order. The rest race, and alternate which
  thread starts first: the last one to the barrier usually goes first."""
  for i in range(200):
    turn = Turn("c1")
    shown = []
    futures = []

    def register():
      futures.append(turn.open_interaction("r1", lambda: shown.append(1)))

    def cancel():
      turn.request_cancel("stop")

    pair = (register, cancel) if i % 2 == 0 else (cancel, register)
    _run_pair(*pair, in_turn=i < 2)
    if i < 2:
      assert shown == [[1], []][i], (i, shown)
    # Whichever won, the waiter is released; a card shown cannot be acted on.
    assert futures[0].cancelled(), "a waiter was stranded"
    assert turn.resolve_interaction("r1", "approve") is False


def exercise_an_abandonment_wakes_a_parked_waiter():
  turn = Turn("c1")
  woke = []

  def park():
    future = turn.open_interaction("r1", lambda: None, note="echo")
    try:
      woke.append(future.result(timeout=10))
    except concurrent.futures.CancelledError:
      woke.append("cancelled")

  waiter = threading.Thread(target=park)
  waiter.start()
  deadline = time.monotonic() + 5
  while not turn.owns_interaction("r1"):
    assert time.monotonic() < deadline, "the interaction was never opened"
    time.sleep(0.005)
  turn.abandon("timeout")
  waiter.join(5)
  assert not waiter.is_alive(), "a waiter was stranded by the abandonment"
  assert woke == ["cancelled"], woke
  assert not turn.owns_interaction("r1")
  assert turn.interaction_note("r1") is None


def exercise_ending_a_turn_again_leaves_its_interactions_cancelled():
  turn = Turn("c1")
  answered = turn.open_interaction("r1", lambda: None)
  dropped = turn.open_interaction("r2", lambda: None)
  assert turn.resolve_interaction("r1", "approve") is True
  turn.request_cancel("stop")
  assert dropped.cancelled() and not turn.owns_interaction("r2")
  turn.request_cancel("again")
  turn.close(TurnOutcome(kind="cancelled"))
  turn.close(TurnOutcome(kind="cancelled"))
  turn.abandon("close")
  assert dropped.cancelled()
  assert answered.result(timeout=1) == "approve", "an answer was taken back"


def exercise_a_response_to_a_waiter_that_gave_up_is_harmless():
  """A waiter may cancel its own future (an event loop being torn down does)
  while the interaction is still pending on the turn."""
  turn = Turn("c1")
  future = turn.open_interaction("r1", lambda: None)
  assert future.cancel()
  assert turn.resolve_interaction("r1", "approve") is True
  assert future.cancelled() and not turn.owns_interaction("r1")


def exercise_interactions_are_cancelled_outside_the_turns_lock():
  """Cancelling a future runs its callbacks, which may wait for a thread that
  needs the turn."""
  for end in (lambda turn: turn.request_cancel("stop"),
              lambda turn: turn.close(TurnOutcome(kind=KIND_FINISHED))):
    turn = Turn("c1")
    seen = []

    def callback(_future):
      t = threading.Thread(
        target=lambda: seen.append(turn.owns_interaction("r1")))
      t.start()
      t.join(1)
      seen.append(t.is_alive())

    turn.open_interaction("r1", lambda: None).add_done_callback(callback)
    end(turn)
    assert seen == [False, False], seen


class _LockWithAGap:
  """A turn's lock that runs ``fn`` once, the first time it is released: the
  other thread that gets in as soon as it can."""

  def __init__(self, lock, fn):
    self._lock = lock
    self._fn = fn
    self.ran = False

  def __enter__(self):
    return self._lock.__enter__()

  def __exit__(self, *exc):
    self._lock.__exit__(*exc)
    if not self.ran:
      self.ran = True
      self._fn()


def exercise_an_interaction_is_found_and_removed_in_one_step():
  """A cancel that gets in as soon as ``resolve_interaction`` lets go of the
  lock finds nothing to cancel: the answer already has the interaction."""
  turn = Turn("c1")
  future = turn.open_interaction("r1", lambda: None)
  turn._lock = gap = _LockWithAGap(
    turn._lock, lambda: turn.request_cancel("stop"))
  returned = turn.resolve_interaction("r1", "approve")
  assert gap.ran and turn.state == CANCELLING
  assert returned is True
  assert not future.cancelled(), "a cancel took an interaction being answered"
  assert future.result(timeout=0) == "approve"


def exercise_a_response_and_a_cancel_race_to_one_result():
  """Whichever takes the interaction first decides it, and what
  ``resolve_interaction`` returns agrees with what the waiter sees. Rounds 0
  and 1 force each order; the rest race, alternating which starts first."""
  for i in range(200):
    turn = Turn("c1")
    future = turn.open_interaction("r1", lambda: None)
    returned = []
    raised = []

    def resolve():
      try:
        returned.append(turn.resolve_interaction("r1", "approve"))
      except Exception as e:
        raised.append(e)

    def cancel():
      try:
        turn.request_cancel("stop")
      except Exception as e:
        raised.append(e)

    pair = (resolve, cancel) if i % 2 == 0 else (cancel, resolve)
    _run_pair(*pair, in_turn=i < 2)
    assert raised == [], raised
    if i < 2:
      assert returned == [i == 0], (i, returned)
    assert future.done(), "a waiter was stranded"
    assert returned == [not future.cancelled()], (returned, future)
    if returned[0]:
      assert future.result(timeout=0) == "approve"
    assert not turn.owns_interaction("r1")


class _Agent:
  pass


def exercise_one_live_worker_for_each_agent():
  agent = _Agent()
  slot = slot_for(agent)
  assert slot_for(agent) is slot
  assert slot_for(_Agent()) is not slot
  assert slot.ready()
  first, _conv, _events = _bound(_Store())
  slot.take(first)
  assert not slot.ready()
  try:
    slot.take(Turn("c2"))
  except RuntimeError as e:
    assert "worker" in str(e)
  else:
    raise AssertionError("a second worker was started on the agent")
  first.close(TurnOutcome(kind=KIND_FINISHED))
  slot.free(first)
  assert not slot.ready(), "the slot is free but the turn is not settled"
  first.settle()
  assert slot.ready()
  # Freeing for a turn that does not hold the slot changes nothing.
  second = Turn("c2")
  slot.take(second)
  slot.free(first)
  assert not slot.ready()
  second.close(TurnOutcome(kind=KIND_FINISHED))
  second.settle()
  assert not slot.ready(), "settled, but its worker has not returned"
  slot.free(second)
  assert slot.ready()


def exercise_an_agent_that_takes_no_attribute_has_one_slot_as_well():
  """The slot is kept on the agent. One whose class allows no new attribute
  gets the same single slot, or a second worker could start on it."""
  class _Fixed:
    __slots__ = ()

  agent, other = _Fixed(), _Fixed()
  kept_elsewhere = turn_module._slots_elsewhere
  before = set(kept_elsewhere)
  try:
    slot = slot_for(agent)
    assert slot_for(agent) is slot
    assert slot_for(other) is not slot
    slot.take(Turn("c1"))
    try:
      slot_for(agent).take(Turn("c2"))
    except RuntimeError as e:
      assert "worker" in str(e)
    else:
      raise AssertionError("a second worker was started on the agent")
    assert slot_for(other).ready() and not slot_for(agent).ready()
    # An id is given again once its object is gone, so the agent is kept with
    # its slot, and an entry counts for that very object.
    assert kept_elsewhere[id(agent)][0] is agent
    kept_elsewhere[id(other)] = (agent, slot)
    assert slot_for(other) is not slot
    slot.free(slot.turn)
  finally:
    for key in set(kept_elsewhere) - before:
      del kept_elsewhere[key]


def exercise_an_abandoned_agent_is_never_ready_again():
  agent = _Agent()
  slot = slot_for(agent)
  turn, _conv, _events = _bound(_Store())
  slot.take(turn)
  turn.abandon("close")
  turn.settle()
  assert not slot.ready()
  slot.free(turn)                       # the worker came back after all
  assert turn.drained
  assert not slot.ready()
  try:
    slot.take(Turn("c2"))
  except RuntimeError:
    pass
  else:
    raise AssertionError("a turn was started on an abandoned agent")


def exercise_drained_follows_the_worker_and_its_children():
  bare = Turn("c0")
  assert bare.drained and bare.wait_drained(0), "no worker was started"
  agent = _Agent()
  parent = Turn("c1")
  slot_for(agent).take(parent)
  assert not parent.drained and parent in undrained_turns()
  child_agent = _Agent()
  child = Turn("c1", parent=parent)
  slot_for(child_agent).take(child)
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  parent.settle()
  slot_for(agent).free(parent)
  assert not parent.drained, "a child is still running"
  assert parent.wait_drained(0.01) is False
  assert parent in undrained_turns() and child in undrained_turns()
  waited = []
  waiter = threading.Thread(
    target=lambda: waited.append(parent.wait_drained(5)))
  waiter.start()
  child.close(TurnOutcome(kind=KIND_FINISHED))
  slot_for(child_agent).free(child)
  waiter.join(5)
  assert waited == [True] and parent.drained and child.drained
  assert parent not in undrained_turns() and child not in undrained_turns()


def exercise_a_childs_worker_undrains_a_parent_that_had_drained():
  """Its parent's worker has returned by then, and so has the worker of its
  parent's parent. Both are listed again until the child's has."""
  grandparent = Turn("c1")
  parent = Turn("c1", parent=grandparent)
  over = [grandparent, parent]
  for turn in over:
    agent = _Agent()
    slot_for(agent).take(turn)
    slot_for(agent).free(turn)
  for turn in over:
    assert turn.drained and turn not in undrained_turns()
  child, agent = Turn("c1", parent=parent), _Agent()
  slot_for(agent).take(child)
  for turn in over + [child]:
    assert not turn.drained, "the child's worker is running"
    assert turn in undrained_turns(), "it is not drained, and not listed"
  slot_for(agent).free(child)
  for turn in over + [child]:
    assert turn.drained and turn not in undrained_turns()


def _held():
  """A function to run on a thread, which says when it has started and then
  waits to be released."""
  def fn():
    fn.started.set()
    assert fn.release.wait(30), "never released"

  fn.started = threading.Event()
  fn.release = threading.Event()
  return fn


def exercise_a_turn_is_not_drained_while_its_thread_runs():
  parent = Turn("c1")
  turn = Turn("c1", parent=parent)
  fn = _held()
  thread = turn.start_thread(fn, name="release")
  try:
    assert isinstance(thread, threading.Thread)
    assert thread.daemon, "it would keep the process alive"
    assert thread.name == "release", thread.name
    assert fn.started.wait(5)
    assert not turn.drained, "drained while its thread is running"
    assert turn.wait_drained(0.05) is False
    assert turn in undrained_turns()
    assert not parent.drained and parent.wait_drained(0.05) is False, \
      "a child's thread is still running"
    assert parent in undrained_turns(), "it is not drained, and not listed"
    woken = []
    waiters = [threading.Thread(
      target=lambda t=t: woken.append(t.wait_drained(60)), daemon=True)
      for t in (turn, parent)]
    for waiter in waiters:
      waiter.start()
      waiter.join(0.05)
      assert waiter.is_alive(), "it did not wait for the thread"
  finally:
    fn.release.set()
  for waiter in waiters:
    waiter.join(5)
  assert woken == [True, True], "a waiter was not woken"
  assert turn.drained and parent.drained
  assert turn not in undrained_turns()
  assert parent not in undrained_turns(), "it is drained, and still listed"
  thread.join(5)
  assert not thread.is_alive()


def exercise_each_of_a_turns_threads_counts():
  """The worker and two threads, which finish one after the other: the turn is
  drained when the last of them has."""
  agent = _Agent()
  turn = Turn("c1")
  slot_for(agent).take(turn)
  first, second = _held(), _held()
  threads = [turn.start_thread(first), turn.start_thread(second)]
  try:
    turn.close(TurnOutcome(kind=KIND_FINISHED))
    slot_for(agent).free(turn)
    assert not turn.drained, "both threads are running"
    assert turn in undrained_turns()
    first.release.set()
    threads[0].join(5)
    assert not turn.drained, "the second thread is running"
    assert turn in undrained_turns()
  finally:
    first.release.set()
    second.release.set()
  assert turn.wait_drained(5) and turn not in undrained_turns()
  # And a worker that is still there counts after the threads are gone.
  other = Turn("c1")
  slot_for(_Agent()).take(other)
  done = other.start_thread(lambda: None)
  done.join(5)
  assert not other.drained, "its worker has not returned"
  assert other in undrained_turns()
  other._worker_ends()
  assert other.drained and other not in undrained_turns()


def exercise_a_thread_that_raises_has_still_finished():
  parent = Turn("c1")
  turn = Turn("c1", parent=parent)
  reported = []
  hook = threading.excepthook
  threading.excepthook = lambda args: reported.append(args.exc_type)

  def bad():
    raise RuntimeError("release failed")

  try:
    turn.start_thread(bad).join(5)
    assert turn.drained, "the thread is over, and is still counted"
    assert parent.drained
    assert turn not in undrained_turns() and parent not in undrained_turns()
  finally:
    threading.excepthook = hook
  assert reported == [RuntimeError], "the failure itself is not hidden"


def exercise_a_thread_that_cannot_start_is_not_waited_for():
  turn = Turn("c1")
  start = threading.Thread.start
  counted = []

  def refused(self):
    counted.append(not turn.drained)
    raise RuntimeError("can't start new thread")

  threading.Thread.start = refused
  try:
    turn.start_thread(lambda: None)
  except RuntimeError as e:
    assert "start" in str(e)
  else:
    raise AssertionError("the failure did not reach the caller")
  finally:
    threading.Thread.start = start
  assert counted == [True], "drained while the thread was being started"
  assert turn.drained, "a thread that never ran is still counted"
  assert turn not in undrained_turns()


def exercise_a_closed_turn_can_still_start_a_thread():
  """It releases what it held after it is over. A parent that had drained by
  then is undrained again until the release is done."""
  parent = Turn("c1")
  agent = _Agent()
  slot_for(agent).take(parent)
  turn = Turn("c1", parent=parent)
  parent.close(TurnOutcome(kind=KIND_FINISHED))
  slot_for(agent).free(parent)
  assert _closed_with_its_parent(turn)
  assert parent.drained and parent not in undrained_turns()
  for settled in (False, True):
    if settled:
      turn.settle()
    fn = _held()
    turn.start_thread(fn)
    try:
      assert fn.started.wait(5), "it was not run"
      assert not turn.drained and turn in undrained_turns()
      assert not parent.drained
      assert parent in undrained_turns(), "it is not drained, and not listed"
    finally:
      fn.release.set()
    assert parent.wait_drained(5) and turn.drained
    assert turn not in undrained_turns() and parent not in undrained_turns()


def exercise_the_slot_names_the_turn_whose_worker_is_running():
  agent = _Agent()
  slot = slot_for(agent)
  assert slot.turn is None
  first = Turn("c1")
  slot.take(first)
  assert slot.turn is first
  first.close(TurnOutcome(kind=KIND_FINISHED))
  first.settle()
  assert slot.turn is first, "over, but its worker has not returned"
  slot.free(first)
  assert slot.turn is None, "its worker has returned"
  second = Turn("c2")
  slot.take(second)
  assert slot.turn is second
  # Also for a worker that comes back after it was given up on.
  second.abandon("close")
  assert slot.turn is second
  slot.free(second)
  assert slot.turn is None, "the abandoned turn's worker has returned"
  assert not slot.ready()


def exercise_settling_twice_at_once_commits_once():
  store = _Store()
  turn, _conv, _events = _bound(store)
  turn.close(TurnOutcome(kind=KIND_FINISHED))
  inside = threading.Event()
  release = threading.Event()

  def slow():
    inside.set()
    assert release.wait(5)

  store.on_save = slow
  results = []
  worker = threading.Thread(target=lambda: results.append(turn.settle()))
  worker.start()
  assert inside.wait(5)
  # The driver does not wait for a replace: it asks, with a bound.
  assert turn.wait_settled(0.01) is False
  assert turn.state == CLOSED
  # A second caller that arrives during the commit waits for it and commits
  # nothing of its own.
  store.on_save = None
  second = threading.Thread(target=lambda: results.append(turn.settle()))
  second.start()
  second.join(0.05)
  assert second.is_alive(), "the second caller did not wait for the commit"
  release.set()
  worker.join(5)
  second.join(5)
  assert turn.wait_settled(5) is True
  assert results == [COMMITTED, COMMITTED] and turn.settle() == COMMITTED
  assert len(store.saved) == 1, store.saved


def exercise_the_module_names_its_states():
  assert (RUNNING, CANCELLING, CLOSED, SETTLED) == (
    "running", "cancelling", "closed", "settled")
  assert (COMMITTED, FAILED, NOT_APPLICABLE) == (
    "committed", "failed", "not_applicable")
  assert turn_module.ABANDON_REASONS == ("timeout", "interrupt", "close")
  assert set(turn_module.OUTCOME_KINDS) == set((
    "finished", "cancelled", "turn_cap", "provider_error",
    "no_terminal_event", "crashed", "abandoned"))


def exercise():
  exercise_a_turn_moves_forward_through_its_states()
  exercise_cancelling_may_be_skipped()
  exercise_a_turn_takes_the_token_it_is_given()
  exercise_the_first_cancel_reason_is_kept()
  exercise_the_reason_of_a_cancel_can_be_read_while_the_turn_runs()
  exercise_every_reason_of_a_cancel_is_kept_in_order()
  exercise_cancel_hooks_run_once()
  exercise_a_hook_registered_after_the_cancel_runs_at_once()
  exercise_a_hook_registered_late_runs_outside_the_turns_lock()
  exercise_a_hook_is_never_left_unrun_by_a_racing_cancel()
  exercise_a_raising_hook_does_not_stop_the_others()
  exercise_a_cancel_reaches_children()
  exercise_a_parents_close_abandons_its_open_child()
  exercise_a_child_that_closed_first_keeps_its_outcome()
  exercise_a_parents_close_reaches_every_generation()
  exercise_a_child_that_fails_to_close_keeps_none_of_the_others_open()
  exercise_a_settle_does_not_hang_when_the_close_of_a_child_is_cut_short()
  exercise_a_settle_waits_for_the_children_to_be_closed()
  exercise_a_child_is_made_in_the_state_its_parent_leaves_it()
  exercise_a_child_made_as_its_parent_closes_is_never_left_running()
  exercise_a_child_is_adopted_in_one_step()
  exercise_an_abandoned_parent_abandons_its_child()
  exercise_orphaned_says_whether_the_parent_is_over()
  exercise_a_parent_and_a_child_never_hold_both_locks()
  exercise_a_turn_names_the_agents_of_its_open_children()
  exercise_the_agents_of_the_children_are_read_under_one_lock_at_a_time()
  exercise_a_hurry_calls_what_waits_for_the_sub_agents()
  exercise_only_a_hurry_calls_what_waits_for_the_sub_agents()
  exercise_a_wait_that_begins_on_a_hurried_turn_is_called_at_once()
  exercise_a_wait_is_never_left_out_by_a_racing_hurry()
  exercise_a_hurry_reaches_the_open_children_at_any_depth()
  exercise_a_hurry_answers_for_a_wait_that_is_over_at_once()
  exercise_a_child_of_a_hurried_turn_is_hurried_as_well()
  exercise_a_hurry_runs_outside_the_turns_locks()
  exercise_a_turn_is_bound_in_one_step()
  exercise_events_and_appends_pass_while_running_and_cancelling()
  exercise_after_closed_an_event_is_not_delivered()
  exercise_after_closed_an_append_changes_nothing()
  exercise_after_closed_an_autosave_writes_nothing()
  exercise_an_autosave_numbered_before_a_close_is_below_the_floor()
  exercise_close_freezes_the_outcome_and_the_snapshot_once()
  exercise_a_turn_whose_snapshot_fails_is_closed_all_the_same()
  exercise_a_failed_snapshot_that_nobody_wanted_is_no_failed_commit()
  exercise_an_outcome_is_not_handed_out_before_the_turn_is_closed()
  exercise_an_abandonment_whose_snapshot_fails_returns_its_outcome()
  exercise_settle_needs_a_closed_turn()
  exercise_the_three_results_of_settling()
  exercise_the_commit_presents_the_lease()
  exercise_a_close_presents_the_lease()
  exercise_a_refused_commit_says_why_it_was_refused()
  exercise_a_commit_that_is_refused_in_passing_is_tried_once_more()
  exercise_a_turn_whose_directory_cannot_be_written_saves_nothing()
  exercise_a_turn_whose_directory_can_be_written_again_is_saved()
  exercise_the_turns_lock_is_not_held_across_a_save()
  exercise_a_cancel_after_closure_is_a_veto()
  exercise_abandon_closes_a_turn_whose_worker_has_not_returned()
  exercise_abandon_on_a_closed_turn_keeps_the_frozen_outcome()
  exercise_the_resume_id_is_decided_at_the_commit()
  exercise_an_interaction_is_registered_and_delivered_in_one_step()
  exercise_a_response_resolves_the_interaction_that_asked()
  exercise_a_cancelling_turn_refuses_new_interactions()
  exercise_a_cancel_wakes_every_waiter_and_a_close_strands_none()
  exercise_a_late_response_is_dropped_but_a_racing_click_still_has_its_note()
  exercise_registration_and_cancellation_race_without_stranding_anyone()
  exercise_an_abandonment_wakes_a_parked_waiter()
  exercise_ending_a_turn_again_leaves_its_interactions_cancelled()
  exercise_a_response_to_a_waiter_that_gave_up_is_harmless()
  exercise_interactions_are_cancelled_outside_the_turns_lock()
  exercise_an_interaction_is_found_and_removed_in_one_step()
  exercise_a_response_and_a_cancel_race_to_one_result()
  exercise_one_live_worker_for_each_agent()
  exercise_an_agent_that_takes_no_attribute_has_one_slot_as_well()
  exercise_an_abandoned_agent_is_never_ready_again()
  exercise_drained_follows_the_worker_and_its_children()
  exercise_a_childs_worker_undrains_a_parent_that_had_drained()
  exercise_a_turn_is_not_drained_while_its_thread_runs()
  exercise_each_of_a_turns_threads_counts()
  exercise_a_thread_that_raises_has_still_finished()
  exercise_a_thread_that_cannot_start_is_not_waited_for()
  exercise_a_closed_turn_can_still_start_a_thread()
  exercise_the_slot_names_the_turn_whose_worker_is_running()
  exercise_settling_twice_at_once_commits_once()
  exercise_the_module_names_its_states()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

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

  def close_snapshot(self, conv_id):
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


def _bound(store=None, lease=None):
  """A turn bound to a conversation of one message, and what it is bound to."""
  conv = Conversation.new("p", "m")
  conv.append(_text("user", "hello"))
  events = []
  turn = Turn(conv.meta.id)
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


def _within(seconds, fn):
  """What ``fn()`` returns, run on a daemon thread; ``None`` if it is still
  waiting after ``seconds``."""
  got = []
  thread = threading.Thread(target=lambda: got.append(fn()), daemon=True)
  thread.start()
  thread.join(seconds)
  return got[0] if got else None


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
  # A child made under a parent that is cancelling, or over, starts cancelled.
  late = Turn("c1", parent=parent)
  assert late.state == CANCELLING and late.cancel.is_set()
  parent.close(TurnOutcome(kind="cancelled"))
  later = Turn("c1", parent=parent)
  assert later.state == CANCELLING
  later.on_cancel(lambda: ran.append("later"))
  assert ran[-1] == "later"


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


def _fails_to_close(turn, exc):
  """Have the close of ``turn`` raise ``exc``, as it takes its snapshot."""
  def snapshot(cut_off):
    raise exc

  turn.bind(snapshot=snapshot)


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
    threads = [threading.Thread(target=fn) for fn in (first, second)]
  else:
    threads = [threading.Thread(target=released, args=(fn,))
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
    slot.free(slot._turn)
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
  exercise_cancel_hooks_run_once()
  exercise_a_hook_registered_after_the_cancel_runs_at_once()
  exercise_a_hook_registered_late_runs_outside_the_turns_lock()
  exercise_a_hook_is_never_left_unrun_by_a_racing_cancel()
  exercise_a_raising_hook_does_not_stop_the_others()
  exercise_a_cancel_reaches_children()
  exercise_events_and_appends_pass_while_running_and_cancelling()
  exercise_after_closed_an_event_is_not_delivered()
  exercise_after_closed_an_append_changes_nothing()
  exercise_after_closed_an_autosave_writes_nothing()
  exercise_an_autosave_numbered_before_a_close_is_below_the_floor()
  exercise_close_freezes_the_outcome_and_the_snapshot_once()
  exercise_a_failed_snapshot_that_nobody_wanted_is_no_failed_commit()
  exercise_an_outcome_is_not_handed_out_before_the_turn_is_closed()
  exercise_settle_needs_a_closed_turn()
  exercise_the_three_results_of_settling()
  exercise_the_commit_presents_the_lease()
  exercise_a_refused_commit_says_why_it_was_refused()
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
  exercise_settling_twice_at_once_commits_once()
  exercise_the_module_names_its_states()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

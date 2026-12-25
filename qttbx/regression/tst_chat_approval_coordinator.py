import concurrent.futures
import threading

from libtbx.utils import format_cpu_times, null_out
from qttbx.widgets.chat.agent.approval import ApprovalCoordinator
from qttbx.widgets.chat.agent.subagent import _HeadlessApprovals
from qttbx.widgets.chat.agent.tools import (
  ToolApprovalRequest, ToolApprovalResponse)
from qttbx.widgets.chat.agent.turn import (
  KIND_CANCELLED, KIND_FINISHED, RUNNING, Turn, TurnOutcome)


def _req(request_id):
  return ToolApprovalRequest(
    request_id=request_id, tool_name="t", tool_source="builtin",
    input={}, risk="write", batch_id=None, allow_remember=True)


def _resp(request_id, decision="approve", remember="none"):
  return ToolApprovalResponse(
    request_id=request_id, decision=decision, remember=remember)


def exercise_open_then_submit_resolves_future():
  """A submitted response resolves the future the opener is waiting on."""
  coord = ApprovalCoordinator()
  coord.attach(Turn(""))
  emitted = []
  fut = coord.open(_req("r1"), emitted.append)
  assert [e.request_id for e in emitted] == ["r1"]
  assert not fut.done()
  assert coord.submit(_resp("r1")) is True
  assert fut.result(timeout=1).decision == "approve"


def exercise_submit_unknown_id_returns_false():
  """A response for an id we never opened is dropped, not applied."""
  coord = ApprovalCoordinator()
  coord.attach(Turn(""))
  assert coord.submit(_resp("nope")) is False


def exercise_a_cancelled_turns_waiter_wakes_and_the_next_turn_works():
  """A turn is cancelled with an approval pending and the next one attached:
  the old waiter wakes with CancelledError, and the new turn's opens work.
  This is the cancel-then-resend scenario at the unit level."""
  coord = ApprovalCoordinator()
  turn = Turn("")
  coord.attach(turn)
  stale = coord.open(_req("old"), lambda r: None)
  turn.request_cancel("stop")
  turn.close(TurnOutcome(kind=KIND_CANCELLED))
  coord.attach(Turn(""))                              # resend / next turn
  try:
    stale.result(timeout=1)
    raise AssertionError("stale future should have been cancelled")
  except concurrent.futures.CancelledError:
    pass
  fresh = coord.open(_req("new"), lambda r: None)
  assert coord.submit(_resp("new")) is True
  assert fresh.result(timeout=1).decision == "approve"


def exercise_submit_after_new_turn_is_dropped():
  """A late click on an earlier turn's card is dropped as soon as the next turn
  is attached, before the earlier one is closed as well as after, so it can
  never be misapplied to the current turn."""
  coord = ApprovalCoordinator()
  earlier, current = Turn(""), Turn("")
  coord.attach(earlier)
  old = coord.open(_req("old"), lambda r: None)
  assert earlier.owns_interaction("old"), "the setup is not what it was"
  coord.attach(current)
  new = coord.open(_req("new"), lambda r: None)
  assert coord.submit(_resp("old", decision="deny")) is False, "it was taken"
  assert not old.done() and not new.done(), "the late answer was applied"
  assert coord.owns("new") and not current.owns_interaction("old")
  earlier.close(TurnOutcome(kind=KIND_CANCELLED))
  assert old.cancelled() and not new.done()
  assert coord.submit(_resp("old", decision="deny")) is False, "after the close"
  assert coord.submit(_resp("new")) is True
  assert new.result(timeout=1).decision == "approve"


def exercise_a_cancel_wakes_every_pending_approval():
  """Stop wakes every approval the turn is waiting on (parallel tool calls)."""
  coord = ApprovalCoordinator()
  turn = Turn("")
  coord.attach(turn)
  a = coord.open(_req("a"), lambda r: None)
  b = coord.open(_req("b"), lambda r: None)
  turn.request_cancel("stop")
  for fut in (a, b):
    try:
      fut.result(timeout=1)
      raise AssertionError("the cancel should have cancelled the future")
    except concurrent.futures.CancelledError:
      pass


def exercise_concurrent_opens_resolve_independently():
  """Two approvals pending at once (the SDK can request parallel tool calls)
  each resolve to their own response -- the case the session's scalar
  _pending_approval_id could not represent."""
  coord = ApprovalCoordinator()
  coord.attach(Turn(""))
  fa = coord.open(_req("a"), lambda r: None)
  fb = coord.open(_req("b"), lambda r: None)
  assert coord.submit(_resp("b", decision="deny")) is True
  assert coord.submit(_resp("a", decision="approve")) is True
  assert fa.result(timeout=1).decision == "approve"
  assert fb.result(timeout=1).decision == "deny"


def exercise_owns_tracks_pending():
  coord = ApprovalCoordinator()
  coord.attach(Turn(""))
  coord.open(_req("a"), lambda r: None)
  assert coord.owns("a") is True
  assert coord.owns("b") is False
  coord.attach(Turn(""))
  assert coord.owns("a") is False


def exercise_blocking_waiter_wakes_on_submit_from_another_thread():
  """result() on the opener's thread wakes when submit() lands on another --
  the AgentSession worker-thread blocking model."""
  coord = ApprovalCoordinator()
  coord.attach(Turn(""))
  fut = coord.open(_req("a"), lambda r: None)
  box = []

  def _wait():
    box.append(fut.result(timeout=2).decision)

  t = threading.Thread(target=_wait)
  t.start()
  assert coord.submit(_resp("a")) is True
  t.join(timeout=2)
  assert box == ["approve"]


def exercise_open_on_closed_coordinator_precancels_without_emitting():
  """After a cancel (Stop) the turn takes no new request: open() must NOT
  surface a card and must return a pre-cancelled future -- so a Stop racing a
  tool-approval open() leaves no phantom card and the caller unwinds at once.
  The next turn attached accepts requests again."""
  coord = ApprovalCoordinator()
  turn = Turn("")
  coord.attach(turn)
  turn.request_cancel("stop")                  # Stop
  emitted = []
  fut = coord.open(_req("r1"), emitted.append)
  assert fut.cancelled(), "closed open() must return a pre-cancelled future"
  assert emitted == [], "closed open() must not emit a card"
  assert not coord.owns("r1"), "closed open() must not register"
  coord.attach(Turn(""))                       # a fresh turn takes them
  fut2 = coord.open(_req("r2"), emitted.append)
  assert not fut2.cancelled()
  assert len(emitted) == 1, emitted            # now emits normally


def exercise_open_emits_under_the_lock():
  """Registering a request and showing its card are one step for a cancel: a
  ``request_cancel`` (Stop) that another thread starts while the card is being
  delivered cannot complete until ``open`` returns. One that could come
  between the two would cancel the future and leave a card on the screen that
  nothing disables. Afterward the future is cancelled, and an answer to the
  card is dropped."""
  coord = ApprovalCoordinator()
  turn = Turn("")
  coord.attach(turn)
  started, finished = threading.Event(), threading.Event()
  seen = []

  def cancel():
    started.set()
    turn.request_cancel("stop")
    finished.set()

  canceller = threading.Thread(target=cancel, daemon=True)

  def emit(req):
    canceller.start()
    assert started.wait(5)
    seen.append(finished.wait(0.3))

  fut = coord.open(_req("r1"), emit)
  assert seen == [False], "the cancel completed while the card was delivered"
  canceller.join(5)
  assert finished.is_set(), "the cancel never completed"
  assert fut.cancelled()
  assert coord.submit(_resp("r1")) is False


def exercise_a_request_is_filed_under_the_turn_attached_when_it_was_opened():
  coord = ApprovalCoordinator()
  first, second, third = Turn("c"), Turn("c"), Turn("c")
  coord.attach(first)
  one = coord.open(_req("one"), lambda r: None)
  assert first.owns_interaction("one") and coord.owns("one")
  coord.attach(second)
  assert first.state == RUNNING and not one.done(), \
    "attaching the next turn touched the first turn's request"
  assert coord.owns("one") is False
  assert coord.submit(_resp("one")) is False and not one.done()
  two = coord.open(_req("two"), lambda r: None)
  assert second.owns_interaction("two") and not first.owns_interaction("two")
  # Each future is woken by its own turn, by a close or by a cancel.
  first.close(TurnOutcome(kind=KIND_FINISHED))
  assert one.cancelled() and not two.done()
  assert coord.submit(_resp("two")) is True
  assert two.result(timeout=1).decision == "approve"
  more = coord.open(_req("more"), lambda r: None)
  coord.attach(third)
  second.request_cancel("stop")
  assert more.cancelled() and third.state == RUNNING


def exercise_the_tool_name_is_kept_until_the_turn_closes():
  coord = ApprovalCoordinator()
  turn = Turn("c")
  coord.attach(turn)
  coord.open(_req("r1"), lambda r: None, tool_name="echo")
  coord.open(_req("r2"), lambda r: None)
  assert coord.tool_name_of("r1") == "echo"
  assert coord.tool_name_of("r2") is None, "opened without a name"
  assert coord.tool_name_of("other") is None
  turn.request_cancel("stop")
  assert coord.tool_name_of("r1") == "echo", "a click that races the cancel"
  turn.close(TurnOutcome(kind=KIND_CANCELLED))
  assert coord.tool_name_of("r1") is None


def exercise_attaching_a_turn_leaves_the_one_before_it_alone():
  coord = ApprovalCoordinator()
  turn = Turn("c")
  coord.attach(turn)
  fut = coord.open(_req("r1"), lambda r: None)
  coord.attach(Turn(""))
  assert turn.state == RUNNING and turn.outcome is None, turn.state
  assert not turn.cancel.is_set() and not fut.done()
  assert coord.submit(_resp("r1")) is False, "it is not the attached turn's"
  other = coord.open(_req("r2"), lambda r: None)
  assert coord.submit(_resp("r2")) is True and other.done()
  assert turn.resolve_interaction("r1", _resp("r1")) is True


def exercise_a_coordinator_with_no_turn_attached():
  """It answers as it does on a turn that is no longer running: a request is
  refused with a future that is already cancelled, and its card is not shown.
  Nothing of it is kept for the turn that is attached next."""
  bare, cancelled, closed = [ApprovalCoordinator() for _ in range(3)]
  turn = Turn("")
  cancelled.attach(turn)
  turn.request_cancel("stop")
  turn = Turn("")
  closed.attach(turn)
  turn.close(TurnOutcome(kind=KIND_CANCELLED))
  for what, coord in (("no turn", bare), ("a cancelled turn", cancelled),
                      ("a closed turn", closed)):
    assert coord.owns("r1") is False, what
    assert coord.tool_name_of("r1") is None, what
    assert coord.submit(_resp("r1")) is False, what
    shown = []
    fut = coord.open(_req("r1"), shown.append, tool_name="echo")
    assert isinstance(fut, concurrent.futures.Future), (what, fut)
    assert fut.cancelled() and shown == [], (what, fut, shown)
    assert coord.owns("r1") is False, what
    assert coord.tool_name_of("r1") is None, what
    assert coord.submit(_resp("r1")) is False, what
  bare.attach(Turn(""))
  assert bare.owns("r1") is False and bare.tool_name_of("r1") is None
  fut = bare.open(_req("r2"), shown.append, tool_name="echo")
  assert [r.request_id for r in shown] == ["r2"] and not fut.done()
  assert bare.tool_name_of("r2") == "echo" and bare.submit(_resp("r2")) is True
  assert fut.result(timeout=1).decision == "approve"


def exercise_the_coordinator_neither_begins_nor_cancels_a_turn():
  """It files requests under the turn it is given. Whoever made that turn
  cancels and closes it."""
  for coord in (ApprovalCoordinator(), _HeadlessApprovals(log=null_out())):
    for name in ("begin_turn", "cancel_turn"):
      assert not hasattr(coord, name), (type(coord).__name__, name)


def exercise_a_child_sessions_request_is_denied_and_not_registered():
  coord = _HeadlessApprovals(log=null_out())
  turn = Turn("c")
  coord.attach(turn)
  shown = []
  fut = coord.open(_req("r1"), shown.append, tool_name="echo")
  assert fut.result(timeout=1).decision == "deny"
  assert [r.request_id for r in shown] == ["r1"]
  assert coord.denied_tools == ["t"]
  assert not coord.owns("r1") and coord.tool_name_of("r1") is None
  assert coord.submit(_resp("r1")) is False


def exercise():
  exercise_open_then_submit_resolves_future()
  exercise_open_on_closed_coordinator_precancels_without_emitting()
  exercise_open_emits_under_the_lock()
  exercise_submit_unknown_id_returns_false()
  exercise_a_cancelled_turns_waiter_wakes_and_the_next_turn_works()
  exercise_submit_after_new_turn_is_dropped()
  exercise_a_cancel_wakes_every_pending_approval()
  exercise_concurrent_opens_resolve_independently()
  exercise_owns_tracks_pending()
  exercise_blocking_waiter_wakes_on_submit_from_another_thread()
  exercise_a_request_is_filed_under_the_turn_attached_when_it_was_opened()
  exercise_the_tool_name_is_kept_until_the_turn_closes()
  exercise_attaching_a_turn_leaves_the_one_before_it_alone()
  exercise_a_coordinator_with_no_turn_attached()
  exercise_the_coordinator_neither_begins_nor_cancels_a_turn()
  exercise_a_child_sessions_request_is_denied_and_not_registered()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

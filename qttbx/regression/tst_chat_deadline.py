"""The one deadline of a way out: ``qttbx.widgets.chat.agent.deadline``.

Each step of a shutdown that can block runs on a thread of its own, has what is
left of the deadline, and is left behind when that is used up. The clock is the
test's where a time is counted, and what blocks is held until the test lets it
go.
"""

import contextlib
import gc
import io
import threading
from types import SimpleNamespace

from libtbx.utils import format_cpu_times
from qttbx.widgets.chat.agent import deadline as deadline_module
from qttbx.widgets.chat.agent.deadline import (
  EXIT_SECONDS, OUTPUT_SECONDS, ExitDeadline, exit_deadline, exit_seconds_of,
  last_exit_deadline, stages_left_behind)


class _Clock:
  """Stands still but for ``pass_`` and for a wait for what never comes."""

  def __init__(self):
    self.now, self.waits = 1000.0, []

  def monotonic(self):
    return self.now

  def pass_(self, seconds):
    self.now += seconds

  def never_comes(self, seconds):
    self.waits.append(seconds)
    self.now += seconds
    return False


@contextlib.contextmanager
def _clock():
  """The module goes by a ``_Clock``, and no shutdown was requested yet."""
  clock = _Clock()
  real = deadline_module.time, deadline_module._last_exit
  deadline_module.time, deadline_module._last_exit = clock, None
  try:
    yield clock
  finally:
    deadline_module.time, deadline_module._last_exit = real


class _Held:
  """A step that blocks until ``let_go``, and then ends, or raises ``exc``."""

  def __init__(self, exc=None):
    self.exc, self.threads = exc, []
    self.reached, self._go = threading.Event(), threading.Event()

  def __call__(self):
    self.threads.append(threading.current_thread())
    self.reached.set()
    assert self._go.wait(60), "the step was never let go"
    if self.exc is not None:
      raise self.exc

  def let_go(self):
    """Let it go, and wait until its thread is down."""
    self._go.set()
    for thread in self.threads:
      thread.join(30)
      assert not thread.is_alive(), thread


def exercise_a_stage_that_finishes():
  ran = []
  assert ExitDeadline(60).stage(
    "a", lambda: ran.append(threading.current_thread())) is True
  assert len(ran) == 1 and ran[0] is not threading.current_thread(), ran
  assert ran[0].daemon, "the end of the program would wait for it"
  assert stages_left_behind() == []


def exercise_a_stage_that_does_not_finish_is_left_behind():
  """The wait for it ends with the time, while it is still held. It is listed
  until it has ended, among others that were left. One that is begun with no
  time left is begun all the same."""
  first, second = _Held(), _Held()
  try:
    deadline = ExitDeadline(0.05)
    assert deadline.stage("the first", first) is False
    assert first.reached.wait(30)
    assert stages_left_behind() == ["the first"], stages_left_behind()
    assert deadline.left() == 0.0, deadline.left()
    assert deadline.stage("the second", second) is False
    assert second.reached.wait(30), "it was not begun"
    assert stages_left_behind() == ["the first", "the second"], (
      stages_left_behind())
    first.let_go()
    assert stages_left_behind() == ["the second"], stages_left_behind()
    second.let_go()
    assert stages_left_behind() == [], stages_left_behind()
    # One that is given some time in any case has it.
    quick = deadline.prepare("quick", lambda: None)
    assert quick.wait(at_least=30) is True, stages_left_behind()
  finally:
    first.let_go()
    second.let_go()


def exercise_what_is_left_is_never_less_than_nothing():
  with _clock() as clock:
    deadline = ExitDeadline(10)
    assert deadline.left() == 10
    clock.pass_(7.5)
    assert deadline.left() == 2.5
    clock.pass_(60)
    assert deadline.left() == 0.0
    clock.waits = []
    assert deadline.wait(clock.never_comes) is False
    assert clock.waits == [0.0], "asked once, with no time"
    assert deadline.wait(lambda seconds: True) is True


def exercise_a_wait_is_made_of_short_steps():
  """They add up to what there is: what is left, less than that where the wait
  has a bound of its own, and never what is kept for the output, but for a wait
  that has some time in any case. Something is called between two of them, on
  the thread that waits, and not after the last."""
  for bound, at_least, total in (
      (None, 0.0, 7.0), (2.0, 0.0, 2.0), (9.0, 0.0, 7.0), (None, 3.0, 7.0),
      (None, 7.5, 7.5)):
    with _clock() as clock:
      deadline, between = ExitDeadline(8, output_seconds=1), []
      deadline.between = lambda: between.append(
        (len(clock.waits), threading.current_thread()))
      assert deadline.wait(
        clock.never_comes, bound, at_least=at_least) is False, bound
      assert abs(sum(clock.waits) - total) < 1e-6, (bound, sum(clock.waits))
      assert max(clock.waits) <= 0.1, (bound, max(clock.waits))
      assert between == [
        (n + 1, threading.current_thread())
        for n in range(len(clock.waits) - 1)], (bound, between[-3:])
      assert abs(deadline.left() - (8 - total)) < 1e-6, (
        bound, deadline.left())


def exercise_an_error_of_a_stage_is_the_callers_if_it_is_there():
  for exc in (RuntimeError("no disk"), SystemExit(3)):
    def fails():
      raise exc

    stage = ExitDeadline(60).prepare("a", fails)
    with contextlib.redirect_stderr(io.StringIO()) as stderr:
      try:
        stage.wait()
      except BaseException as e:
        assert e is exc, repr(e)
      else:
        raise AssertionError("%r was lost" % exc)
    assert stage.ended and stages_left_behind() == [], repr(exc)
    assert stage.wait() is True, "it was raised twice"
    assert stderr.getvalue() == "", stderr.getvalue()


def exercise_an_error_that_comes_late_is_said():
  """In one line, on stderr and in each log, also if one of them cannot be
  written. The stage is listed until that is done, so that a program that waits
  for it has the line."""
  class Log(io.StringIO):
    def write(self, text):
      listed.append(stages_left_behind())
      return super().write(text)

  class Full:
    def write(self, text):
      raise OSError("no space left")

  listed, log, full = [], Log(), Full()
  held = _Held(OSError("the server\nis gone"))
  try:
    with contextlib.redirect_stderr(io.StringIO()) as stderr:
      deadline = ExitDeadline(0.05, logs=(full, None, log))
      assert deadline.stage("closing the agent", held) is False
      assert held.reached.wait(30)
      assert stderr.getvalue() == log.getvalue() == ""
      held.let_go()
    said = "chat: closing the agent failed: the server is gone\n"
    assert stderr.getvalue() == log.getvalue() == said, (
      stderr.getvalue(), log.getvalue())
    assert listed and set(map(tuple, listed)) == {("closing the agent",)}, (
      listed)
    assert stages_left_behind() == []
  finally:
    held.let_go()


def exercise_a_stage_can_be_waited_for_again():
  """An interrupt ends the wait and leaves the stage where it is. It is not
  begun a second time, and is not listed while somebody waits for it. What it
  raises goes to that one."""
  held, listed = _Held(RuntimeError("no disk")), []
  try:
    deadline = ExitDeadline(60)
    stage = deadline.prepare("a", held)

    def interrupted():
      raise KeyboardInterrupt

    deadline.between = interrupted
    try:
      stage.wait()
    except KeyboardInterrupt:
      pass
    else:
      raise AssertionError("the interrupt was lost")
    assert held.reached.wait(30) and not stage.ended
    assert stages_left_behind() == ["a"], stages_left_behind()

    def let_go():
      listed.append(stages_left_behind())
      held._go.set()

    deadline.between = let_go
    try:
      stage.wait()
    except RuntimeError as e:
      assert e is held.exc
    else:
      raise AssertionError("the error was lost")
    assert listed[0] == [], listed
    assert len(held.threads) == 1, "it was begun again"
    assert stages_left_behind() == []
  finally:
    held.let_go()


def exercise_a_stage_runs_here_where_no_thread_is_to_be_had():
  class Thread:
    def __init__(self, **kwargs):
      pass

    def start(self):
      raise RuntimeError("can't start new thread")

  ran, real = [], deadline_module.threading
  deadline_module.threading = SimpleNamespace(Thread=Thread,
                                              Event=threading.Event)
  try:
    assert ExitDeadline(60).stage(
      "a", lambda: ran.append(threading.current_thread())) is True
  finally:
    deadline_module.threading = real
  assert ran == [threading.current_thread()], ran


def exercise_a_shutdown_has_the_agents_time_and_five_seconds():
  """What is waited for leaves the last second alone."""
  for agent, seconds in ((SimpleNamespace(), 10.0),
                         (SimpleNamespace(cancel_drain_seconds=16.1), 21.1)):
    assert exit_seconds_of(agent) == seconds
    with _clock() as clock:
      deadline = exit_deadline(agent)
      assert abs(deadline.left() - seconds) < 1e-6, deadline.left()
      deadline.wait(clock.never_comes)
      assert abs(deadline.left() - OUTPUT_SECONDS) < 1e-6, deadline.left()
  assert (EXIT_SECONDS, OUTPUT_SECONDS) == (5.0, 1.0)


def exercise_a_deadline_can_be_shortened_and_not_lengthened():
  """A second interrupt takes the worker's part off a shutdown that is under
  way: from then on it has at most the five seconds that are fixed. A wait that
  has begun ends with it, and so does that of whoever ends the program, who
  goes by the same object. What a wait has in any case it keeps. Whether it was
  shortened can be asked: not if that took nothing off."""
  agent = SimpleNamespace(cancel_drain_seconds=16.1)
  for passed, shortened, left in (
      (0.0, (), 5.0), (3.0, (), 5.0), (18.0, (), 21.1 - 18.0),
      (0.0, (2.0,), 2.0), (0.0, (60.0,), 21.1), (3600.0, (), 0.0)):
    with _clock() as clock:
      deadline = exit_deadline(agent)
      clock.pass_(passed)
      assert deadline.shortened is False
      whole = deadline.left()
      deadline.shorten(*shortened)
      assert abs(deadline.left() - left) < 1e-6, (passed, shortened,
                                                  deadline.left())
      assert deadline.shortened is (left < whole - 1e-6), (passed, shortened)
      deadline.shorten(3600.0)
      assert abs(deadline.left() - left) < 1e-6, (passed, "lengthened")
      assert last_exit_deadline() is deadline, passed
  for at_least, total in ((0.0, 2.0 + 5.0 - OUTPUT_SECONDS), (12.0, 12.0)):
    with _clock() as clock:
      deadline = exit_deadline(agent)

      def between():
        if sum(clock.waits) >= 2.0 - 1e-6 and not shortened_at:
          shortened_at.append(clock.now)
          deadline.shorten()

      shortened_at, deadline.between = [], between
      assert deadline.wait(clock.never_comes, at_least=at_least) is False
      assert shortened_at and abs(sum(clock.waits) - total) < 0.1, (
        at_least, sum(clock.waits))


def exercise_what_a_shutdown_has_left_behind():
  """A deadline tells which of its own stages were not done when nobody waited
  for them any more, also once they have ended. One that was waited for again
  and was done then is none of them, and nor is one of another shutdown."""
  held, other = [_Held() for _ in range(3)], _Held()
  with _clock():
    deadline, another = ExitDeadline(0), ExitDeadline(0)
    try:
      done = deadline.prepare("done", lambda: None)
      assert done.wait(at_least=60) is True
      stages = [deadline.prepare("stage %d" % i, held[i]) for i in range(3)]
      for stage in stages:
        assert stage.wait() is False
      assert another.stage("another's", other) is False
      assert deadline.left_behind() == ["stage 0", "stage 1", "stage 2"], (
        deadline.left_behind())
      assert another.left_behind() == ["another's"], another.left_behind()
      held[0].let_go()
      held[1]._go.set()
      assert stages[1].wait(at_least=60) is True
      assert deadline.left_behind() == ["stage 0", "stage 2"], (
        deadline.left_behind())
    finally:
      for step in held + [other]:
        step.let_go()
  assert ExitDeadline(60).left_behind() == []


def exercise_what_is_left_to_the_next_wait_is_done_once():
  """As it begins, on the thread that waits, and before anything else of it. It
  is no step of that wait: one that ends at once has it as well."""
  deadline, done = ExitDeadline(60), []
  deadline.at_next_wait = lambda: done.append(threading.current_thread())
  assert deadline.stage("a stage that nobody waits for", lambda: None) is True
  assert done == [threading.current_thread()], done
  assert deadline.at_next_wait is None
  assert deadline.wait(lambda seconds: done.append(seconds) or True) is True
  assert len(done) == 2 and done[1] > 0, done

  def fails():
    raise KeyboardInterrupt

  deadline.at_next_wait = fails
  for raises in (True, False):
    try:
      deadline.wait(lambda seconds: True)
    except KeyboardInterrupt:
      assert raises, "it was done again"
    else:
      assert not raises, "the interrupt was lost"


def exercise_a_deadline_is_shortened_without_a_lock():
  """A signal handler does it, on the thread that it interrupts. That can hold
  the module's lock just then, and would wait for itself for good."""
  with _clock():
    deadline, lock = ExitDeadline(60), threading.Lock()
    returned = threading.Event()

    def interrupted():
      lock.acquire()                           # given back below
      deadline.shorten(2.0)
      returned.set()

    real, deadline_module._lock = deadline_module._lock, lock
    thread = threading.Thread(target=interrupted, daemon=True)
    try:
      thread.start()
      assert returned.wait(30), "it waits for a lock that its own thread has"
      assert deadline.left() == 2.0, deadline.left()
    finally:
      deadline_module._lock = real
      lock.release()                           # one that is stuck goes on
      thread.join(30)


def exercise_the_last_exit_deadline_is_the_longest():
  """Of all that were requested, also when its time is up: nobody takes that
  for a program that has none. A second window that closes does not shorten what
  the first one has. A deadline that is not of a shutdown is none of them."""
  slow = SimpleNamespace(cancel_drain_seconds=20.0)
  quick = SimpleNamespace(cancel_drain_seconds=1.0)
  with _clock() as clock:
    assert last_exit_deadline() is None
    first = exit_deadline(slow)
    assert last_exit_deadline() is first
    clock.pass_(5)
    exit_deadline(quick)
    ExitDeadline(3600)
    assert last_exit_deadline() is first, "a second window shortened it"
    clock.pass_(60)
    assert last_exit_deadline() is first and first.left() == 0.0
    last = exit_deadline(quick)
    assert last_exit_deadline() is last


def exercise_a_deadline_keeps_no_log_open():
  """It outlives the window whose log it has. A log of a type that nobody can
  refer to weakly is kept."""
  class Fixed:
    __slots__ = ()

  log, fixed = io.StringIO(), Fixed()
  deadline = ExitDeadline(60, logs=[log, None, fixed])
  assert deadline.logs == [log, fixed], deadline.logs
  del log
  gc.collect()
  assert deadline.logs == [fixed], deadline.logs


def exercise():
  exercise_a_stage_that_finishes()
  exercise_a_stage_that_does_not_finish_is_left_behind()
  exercise_what_is_left_is_never_less_than_nothing()
  exercise_a_wait_is_made_of_short_steps()
  exercise_an_error_of_a_stage_is_the_callers_if_it_is_there()
  exercise_an_error_that_comes_late_is_said()
  exercise_a_stage_can_be_waited_for_again()
  exercise_a_stage_runs_here_where_no_thread_is_to_be_had()
  exercise_a_shutdown_has_the_agents_time_and_five_seconds()
  exercise_a_deadline_can_be_shortened_and_not_lengthened()
  exercise_what_a_shutdown_has_left_behind()
  exercise_what_is_left_to_the_next_wait_is_done_once()
  exercise_a_deadline_is_shortened_without_a_lock()
  exercise_the_last_exit_deadline_is_the_longest()
  exercise_a_deadline_keeps_no_log_open()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

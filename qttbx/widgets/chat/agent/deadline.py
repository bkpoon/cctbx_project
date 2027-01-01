"""One deadline for all that is left to do on the way out.

A window that closes, or a run without one that ends, still waits for its
worker, saves the turn, closes the agent and its connections, and gives the
conversation back. Each of these can block: on a server that does not answer, or
on a file system that does not. An ``ExitDeadline`` bounds them together. It
begins when the shutdown is requested, and each step has what is left of it.

A step that can block is a *stage*. It runs on a thread of its own, and is left
behind when the time is up: nobody waits for it any more, and it goes on for as
long as the process does. It can still write then.

So the lease on the conversation is given back at the end, whatever was left
behind, and it is revoked before the marker is removed. What was left behind and
has not begun to write by then is refused: a save of the transcript or its
metadata, and every write that is made for the holder of the lease
(``storage.Holder``), such as what an agent that is closing knows of its jobs,
and the last of its session. A write that has begun keeps the marker, and with
it the next owner out, until it is done (``storage.release_lease``). Two writes
present no lease, and can still land when somebody else has the conversation: a
sub-agent's record and an attachment. Each is a file of its own, which replaces
nothing.

Nothing here ends the process, and nor does a window or a runner: they can be
part of another program. The executable does, once it has asked
``stages_left_behind`` and ``turn.undrained_turns``. It has what is left of the
deadline for that, which it gets from ``last_exit_deadline``.

Pure Python: no Qt.
"""

import sys
import threading
import time
import weakref

from qttbx.widgets.chat.agent.base import cancel_drain_seconds_of


#: What a shutdown has beyond the time that its worker gets to return, in
#: seconds.
EXIT_SECONDS = 5.0

#: The last of these, which the waits of a shutdown leave alone: what the
#: program has written is to come out before it ends.
OUTPUT_SECONDS = 1.0

#: What a save has at least, in seconds, also if the time is up as it begins: a
#: slot of a program that the window is a part of can use up all of it, in the
#: waits in which events are processed, and nothing may be in the way of the
#: save. A conversation of 50 MB takes a tenth of a second on a local disk, so
#: this is ten times that, for a share on the network. It is not more, since a
#: save that does block holds up the shutdown beyond its deadline by this much.
SAVE_SECONDS = 1.0

# The longest single call of a wait, in seconds. Python handles a signal (a
# Ctrl-C) between two calls, and a window processes its events there.
_STEP_SECONDS = 0.05

_lock = threading.Lock()
_left_behind = []                  # stages that nobody waits for any more
_last_exit = None                  # see last_exit_deadline


class ExitDeadline:
  """The time that a shutdown has in all, counted from now.

  Parameters
  ----------
  seconds : float
  output_seconds : float, optional
      The part of it, at its end, in which nothing is waited for (``wait``, and
      so each stage).
  logs : iterable of file-like, optional
      What is to be flushed by then, beside standard output and standard error.
      They are not kept open for that.

  Attributes
  ----------
  between : callable or None
      ``between()`` is called between two steps of a wait, on the thread that
      waits. Set by who waits, for as long as it does: a window processes
      events there.
  at_next_wait : callable or None
      ``at_next_wait()`` is called once, as the next wait begins, on the thread
      that waits. Set by who has done with the deadline, for whoever goes by it
      next: what the program's own window leaves to the program.
  shortened : bool
      Whether somebody has taken time off it (``shorten``).
  """

  def __init__(self, seconds, output_seconds=0.0, logs=()):
    self._ends = time.monotonic() + seconds
    self._output_seconds = output_seconds
    self._logs = [_reference(log) for log in logs if log is not None]
    self.between = self.at_next_wait = None
    self.shortened = False
    self._left = []                  # its stages that were left behind

  @property
  def logs(self):
    """Those of the logs that are still in use."""
    return [log for log in (ref() for ref in self._logs) if log is not None]

  def left_behind(self):
    """The names of its stages that were not done when nobody waited for them
    any more, whatever has become of them since. Those of every shutdown that
    are still running are ``stages_left_behind``."""
    with _lock:
      return [stage.name for stage in self._left]

  def left(self):
    """The seconds that are left, never less than zero."""
    return max(0.0, self._ends - time.monotonic())

  def shorten(self, seconds=None):
    """From now on there are at most ``seconds`` left. A deadline that ends
    before that stays as it is: this never lengthens one.

    For who asks a run, a window or the program to end soon that is on its way
    out: with a second Ctrl-C, with one while the window closes, or with one
    while the program waits at its end. It counts for the waits that have
    begun, and for whoever goes by the same object later
    (``last_exit_deadline``). Takes no lock, so that a signal handler can call
    it.

    Parameters
    ----------
    seconds : float, optional
        ``EXIT_SECONDS`` if it is not given: what a shutdown has beyond the
        time that its worker gets.
    """
    if seconds is None:
      seconds = EXIT_SECONDS
    ends = time.monotonic() + seconds
    if ends < self._ends:
      self._ends, self.shortened = ends, True

  def wait(self, come, seconds=None, at_least=0.0):
    """Wait, in short steps, until something has come or the time is up.

    Parameters
    ----------
    come : callable
        ``come(seconds)`` waits for at most that long and returns whether it has
        come. Called at least once, with 0 if there is no time.
    seconds : float, optional
        A bound of this wait's own, if that is less than what is left.
    at_least : float, optional
        What this wait has in any case, also where less is left, or comes to be
        (``shorten``). For what takes no time unless it blocks.

    Returns
    -------
    bool
        Whether it has come.

    Raises
    ------
    KeyboardInterrupt
        A Ctrl-C that arrives meanwhile, where its handler raises that. It ends
        the wait.
    """
    first, self.at_next_wait = self.at_next_wait, None
    if first is not None:
      first()
    began = time.monotonic()
    while True:
      ends = self._ends - self._output_seconds   # it can have been shortened
      if seconds is not None:
        ends = min(ends, began + seconds)
      ends = max(ends, began + at_least)
      left = max(0.0, ends - time.monotonic())
      if come(min(left, _STEP_SECONDS)):
        return True
      if not left:
        return False
      if self.between is not None:
        self.between()

  def prepare(self, name, fn):
    """A ``Stage`` that calls ``fn()``, not begun yet."""
    return Stage(self, name, fn)

  def stage(self, name, fn):
    """Call ``fn()`` on a thread of its own and wait for it. Returns whether it
    has finished; if not, it is left behind (``Stage.wait``)."""
    return self.prepare(name, fn).wait()


class Stage:
  """A step of a shutdown that can block, on a daemon thread of its own.

  Made by ``ExitDeadline.prepare``.

  Attributes
  ----------
  name : str
      What it does, for ``stages_left_behind`` and for its error.
  """

  def __init__(self, deadline, name, fn):
    self.name = name
    self._deadline, self._fn = deadline, fn
    self._begun = False
    self._ended = threading.Event()
    self._error = None

  @property
  def ended(self):
    """Whether it has finished, however it did."""
    return self._ended.is_set()

  def begin(self):
    """Start it, unless it was. Where there is no thread to be had it runs
    here, since what it does is needed all the same."""
    if self._begun:
      return
    self._begun = True
    try:
      threading.Thread(target=self._run, daemon=True,
                       name="chat-exit: %s" % self.name).start()
    except RuntimeError:
      self._run()

  def wait(self, at_least=0.0):
    """Begin it, and wait for it for what is left of the deadline. It can be
    waited for again, after an interrupt.

    Parameters
    ----------
    at_least : float, optional
        As for ``ExitDeadline.wait``.

    Returns
    -------
    bool
        Whether it has finished. If not, it is left behind: it goes on, and is
        in ``stages_left_behind`` until it ends.

    Raises
    ------
    BaseException
        What it raised, once. An error that comes when nobody waits any more is
        said on stderr and in the logs.
    KeyboardInterrupt
        A Ctrl-C that arrives meanwhile, where its handler raises that. The
        stage is left behind.
    """
    with _lock:
      for left in (_left_behind, self._deadline._left):
        if self in left:
          left.remove(self)
    self.begin()
    try:
      self._deadline.wait(self._ended.wait, at_least=at_least)
    finally:
      with _lock:
        if not self._ended.is_set():
          _left_behind.append(self)
          self._deadline._left.append(self)
    if not self._ended.is_set():
      return False
    error, self._error = self._error, None
    if error is not None:
      raise error
    return True

  def _run(self):
    fn, self._fn = self._fn, None
    try:
      fn()
    except BaseException as exc:
      self._error = exc
    fn = None                      # what it held on to is let go of here
    with _lock:
      if self not in _left_behind:
        self._ended.set()
        return
    # Nobody waits any more. It is listed until its error is said.
    error, self._error = self._error, None
    if error is not None:
      self._say("%s failed: %s" % (self.name, str(error) or repr(error)))
    with _lock:
      if self in _left_behind:
        _left_behind.remove(self)
      self._ended.set()

  def _say(self, what):
    line = "chat: %s" % " ".join(what.split())
    for stream in self._deadline.logs + [sys.stderr]:
      try:
        if stream is not None:             # a GUI process may have no stderr
          print(line, file=stream)
      except Exception:
        pass                               # closed: the others are left


def _reference(log):
  try:
    return weakref.ref(log)
  except TypeError:                # of a type that takes none
    return lambda: log


def stages_left_behind():
  """What is still running of the stages that a shutdown did not wait for to
  their end.

  Returns
  -------
  list of str
      Their names.
  """
  with _lock:
    return [stage.name for stage in _left_behind]


def exit_seconds_of(agent):
  """How long a shutdown may take in all, in seconds, with ``agent``'s worker
  running."""
  return cancel_drain_seconds_of(agent) + EXIT_SECONDS


def exit_deadline(agent, logs=()):
  """The deadline of a shutdown that is requested now, of a window or of a run
  without one.

  Parameters
  ----------
  agent : object
      Whose worker is to return: it says how long that may take.
  logs : iterable of file-like, optional
      As for ``ExitDeadline``.

  Returns
  -------
  ExitDeadline
      Also what ``last_exit_deadline`` returns from now on, unless another
      shutdown has longer.
  """
  global _last_exit
  deadline = ExitDeadline(exit_seconds_of(agent), OUTPUT_SECONDS, logs)
  with _lock:
    if _last_exit is None or deadline._ends > _last_exit._ends:
      _last_exit = deadline
  return deadline


def last_exit_deadline():
  """The deadline of the shutdown that has the longest, of all that were
  requested in this process (``exit_deadline``); also when its time is up. A
  window that closes later cannot shorten the time of an earlier one.

  Returns
  -------
  ExitDeadline or None
      ``None`` if there was none.
  """
  with _lock:
    return _last_exit

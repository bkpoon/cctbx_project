"""What the holder of a conversation writes beside its transcript.

A save of the transcript decides at its replace whether its lease may write.
The other files of a conversation, such as the history of its jobs, are written
by code that knows nothing of leases. It is given a ``Holder``, through which
storage decides the same for each of those writes, and a conversation is
deleted by the same rule.

The lease itself, and what a save makes of it, is in
``tst_chat_storage_lease.py``, which also has the helpers.
"""

import os.path as _osp
import sys as _sys

_sys.path.insert(0, _osp.dirname(_osp.abspath(__file__)))

import contextlib
import errno
import json
import os
import shutil
import stat
import threading
from pathlib import Path

from libtbx.utils import format_cpu_times, null_out, Sorry
from qttbx.regression.chat_test_support import (
  held_by_another_process, save_and_release, save_in_another_process)
from qttbx.widgets.chat.agent import storage as storage_module
from qttbx.widgets.chat.agent.storage import (
  ConversationStorage, LOCK_ACQUIRED, LOCK_HELD, SAVE_REFUSED, SAVE_WRITTEN,
  SaveRefused)
from tst_chat_storage_lease import (
  _acquire_in_another_process, _conv, _denied, _marker, _no_marker,
  _patched, _paused_poll, _poll_cannot_read, _project, _stalled_save, _text,
  _texts, _texts_on_disk, _unreadable, _without_a_marker,
  _write_as_another_process)


def _entry(storage, cid):
  return storage_module._order_for(storage._order_key(cid))


def _all_of(tmp):
  """Everything in the project: each path, and what a file holds."""
  return {str(p.relative_to(tmp)): p.read_bytes() if p.is_file() else None
          for p in tmp.rglob("*")}


def _clear(log):
  log.seek(0)
  log.truncate(0)


def _unreadable_marker():
  return _patched(storage_module, "_marker_state",
                  lambda p: storage_module._MARKER_UNREADABLE)


@contextlib.contextmanager
def _counted_looks():
  """The comparisons with the transcript on disk made while this lasts, as a
  list with an item for each."""
  looks = []
  real_disk = storage_module._transcript_on_disk

  def disk(*args):
    looks.append(args)
    return real_disk(*args)

  with _patched(storage_module, "_transcript_on_disk", disk):
    yield looks


@contextlib.contextmanager
def _held_write(storage, lease, raises=None):
  """Run a write of another file under ``lease`` on a thread of its own until
  it is at it. Yields ``resume()``, which lets it go on, returns when it is
  over, and says what became of it: what ``write_under`` returned or raised."""
  inside = threading.Event()
  go_on = threading.Event()
  results = []

  def write():
    inside.set()
    assert go_on.wait(120)
    if raises is not None:
      raise raises

  def run():
    try:
      results.append(storage.write_under(lease, "the job history", write))
    except BaseException as e:
      results.append(e)

  def resume():
    go_on.set()
    thread.join(20)
    assert not thread.is_alive()
    return results[0]

  thread = threading.Thread(target=run, daemon=True)
  thread.start()
  try:
    assert inside.wait(20), ("the write was not begun", results)
    yield resume
  finally:
    go_on.set()
    thread.join(20)


def _refused_to_delete(storage, cid, **lease):
  """What the user is told of a conversation that is not deleted."""
  before = _all_of(storage.project_dir)
  try:
    storage.delete(cid, **lease)
  except Sorry as e:
    assert _all_of(storage.project_dir) == before, "something was removed"
    return str(e)
  raise AssertionError("the conversation was deleted")


# ---- the look ---------------------------------------------------------------

def exercise_the_look_says_what_a_save_would_say():
  """Whether a write may be made is asked without making one. Each refusal has
  the reason that a save gets in the same state, and says as that does whether
  it can be over the next moment. So does that of a write."""
  for case, words in (
      ("no lease", ["does not hold the conversation"]),
      ("revoked", ["no longer holds the conversation"]),
      ("a later owner", ["no longer holds the conversation"]),
      ("held", ["is open in another"]),
      ("held, by one that saved", ["since it was opened", "has it open"]),
      ("marker", ["lock file (.open) cannot be read"]),
      ("saved elsewhere", ["since it was opened here"]),
      ("files", ["files cannot be read"])):
    with _project() as (tmp, storage, log), contextlib.ExitStack() as during:
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      assert storage.write_refusal(lease) is None, case
      if case in ("revoked", "a later owner"):
        storage.release_lease(lease)
        if case == "a later owner":
          assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED
      if case in ("held, by one that saved", "saved elsewhere", "files"):
        storage.clear_conversation_lock(cid)
      if case in ("held, by one that saved", "saved elsewhere"):
        save_in_another_process(tmp, cid, text="THEIRS")
      if case.startswith("held"):
        during.enter_context(held_by_another_process(storage, cid))
      if case == "marker":
        during.enter_context(_unreadable_marker())
      if case == "files":
        during.enter_context(_unreadable("messages.json", "meta.json"))
      shown = None if case == "no lease" else lease
      _clear(log)
      refused = storage.write_refusal(shown)
      assert isinstance(refused, SaveRefused), (case, refused)
      assert refused == SAVE_REFUSED and refused != SAVE_WRITTEN, case
      assert log.getvalue() == "", (case, "a look is no news", log.getvalue())
      for text in words:
        assert text in refused.reason, (case, refused.reason)
      saved = storage.save_snapshot(conv, reindex=False, lease=shown)
      assert saved == SAVE_REFUSED and saved.reason == refused.reason, (
        case, refused.reason, saved)
      written = storage.write_under(shown, "the job history", None)
      for answer in (refused, saved, written):
        assert answer.passing is (case in ("marker", "files")), (
          case, answer.reason, answer.passing)


def exercise_what_lasts_is_not_called_passing_for_an_unreadable_marker():
  """Another process has saved the conversation, and that is known here. It
  stays so until the conversation is loaded again, and no try before that is of
  any use. So no refusal says that it can be over the next moment, also if the
  marker cannot be read just then. Once the conversation was loaded, only the
  marker is in the way, and that can be."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    known = storage.write_refusal(lease)
    assert lease.behind and known.passing is False, known.reason
    for loaded in (False, True):
      if loaded:
        conv = storage.load(cid)
        assert lease.behind is False
      with _unreadable_marker():
        answers = (storage.write_refusal(lease),
                   storage.save_snapshot(conv, reindex=False, lease=lease),
                   storage.write_under(lease, "the job history", None))
      for answer in answers:
        assert "lock file (.open) cannot be read" in answer.reason, (
          loaded, answer.reason)
        assert answer.passing is loaded, (loaded, answer.passing)


def exercise_the_look_allows_the_holder():
  """Under our own marker, and with none as long as nobody else came. Where
  nothing can be written the writer finds that out by itself."""
  for case in ("our marker", "unlocked", "unlocked, and one came and left",
               "never had one", "unwritable"):
    with _project() as (tmp, storage, _log), contextlib.ExitStack() as during:
      conv = _conv("one")
      cid = conv.meta.id
      if case in ("never had one", "unwritable"):
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid, case == "unwritable")
      else:
        _status, lease = storage.first_save(conv)
      if case.startswith("unlocked"):
        storage.clear_conversation_lock(cid)
      if case.endswith("came and left"):
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=True" % LOCK_ACQUIRED
      if case == "unwritable":
        during.enter_context(_denied())
        assert lease.unwritable
      refused = storage.write_refusal(lease)
      assert refused is None, (case, refused.reason)


def exercise_the_look_changes_nothing():
  """A writer's thread asks, at any time. That puts no marker there, makes no
  directory, removes nothing and says nothing."""
  for case in ("our marker", "unlocked", "saved elsewhere", "deleted",
               "never had a directory"):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id
      if case == "never had a directory":
        def denied(*args, **kwargs):
          raise OSError(errno.ENOSPC, "injected")
        with _patched(Path, "mkdir", denied):
          _status, lease = storage.acquire_lease(cid)
        assert not (tmp / ".phenix_agent").exists()
      else:
        _status, lease = storage.first_save(conv)
      if case != "our marker":
        storage.clear_conversation_lock(cid)
      if case == "saved elsewhere":
        save_in_another_process(tmp, cid, text="THEIRS")
      if case == "deleted":
        shutil.rmtree(storage.conv_dir(cid))
      before = _all_of(tmp)
      _clear(log)
      for _ in range(2):
        refused = storage.write_refusal(lease)
        assert (refused is not None) == (case == "saved elsewhere"), case
      assert _all_of(tmp) == before, (case, "the look changed the project")
      assert log.getvalue() == "", (case, log.getvalue())
      assert not lease.revoked, case


def exercise_the_look_reads_the_transcript_only_when_that_is_owed():
  """Under our marker nobody else has saved, and the files are left alone: a
  writer may ask many times in a turn. Without it they are read, until it is
  known that the lease is behind. So they are if the last comparison could not
  be made, also with the marker in place."""
  with _project() as (tmp, storage, _log), _counted_looks() as looks:
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    del looks[:]
    assert storage.write_refusal(lease) is None and looks == []
    storage.clear_conversation_lock(cid)
    assert storage.write_refusal(lease) is None
    assert len(looks) == 1, looks
    save_in_another_process(tmp, cid, text="THEIRS")
    assert "since it was opened" in storage.write_refusal(lease).reason
    assert len(looks) == 2 and lease.behind is True, looks
    assert "since it was opened" in storage.write_refusal(lease).reason
    assert len(looks) == 2, "it is known, and the whole file is read for it"
    storage.release_lease(lease)
    # A lease that is behind from the start, with its marker.
    _status, lease = storage.acquire_lease(cid)
    del looks[:]
    assert lease.behind and lease.has_marker
    assert "since it was opened" in storage.write_refusal(lease).reason
    assert looks == [], looks
    storage.load(cid)
    del looks[:]
    assert storage.write_refusal(lease) is None and looks == []
    # A comparison that could not be made when the lease was taken.
    storage.release_lease(lease)
    save_in_another_process(tmp, cid, text="AGAIN")
    with _unreadable("messages.json", "meta.json"):
      _status, lease = storage.acquire_lease(cid)
      assert storage.own_lock_intact(cid) and not lease.behind
      assert "files cannot be read" in storage.write_refusal(lease).reason
    del looks[:]
    assert "since it was opened" in storage.write_refusal(lease).reason
    assert len(looks) == 1, looks


def exercise_a_look_beside_a_poll_that_puts_the_marker_back():
  """Another process saves and leaves just before a poll puts our marker back,
  and the poll has yet to compare once more. The marker on disk is ours, and
  does not show that nobody else has saved."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    with _paused_poll(storage, lease, lambda: save_in_another_process(
        tmp, cid, text="THEIRS")) as resume:
      assert storage.own_lock_intact(cid) and not lease.behind
      refused = storage.write_refusal(lease)
      assert refused is not None, "the marker was taken for a settled one"
      assert "since it was opened here" in refused.reason, refused.reason
      assert resume() == LOCK_ACQUIRED
    assert lease.behind is True and not _marker(storage, cid).exists()


def exercise_an_older_look_does_not_settle_the_marker():
  """A writer's look has read the files. Then another process's save is there,
  and a poll finds it with our marker in place. The writer's look is over just
  before the poll decides about the marker, and has found nobody: that is what
  it read, and it is out of date. The marker goes all the same, or stays on
  trial if the poll could not read the files. What comes later is refused: a
  write would go over the other one's file, and a delete would take its
  conversation away."""
  for came in ("before the marker was put back", "late, under our marker",
               "before the marker was put back, and the poll cannot read"):
    for asked in ("a write", "a delete"):
      where = (came, asked)
      with _project() as (tmp, storage, _log), \
           contextlib.ExitStack() as during:
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
        late, blind = came.startswith("late"), came.endswith("cannot read")
        if late:                        # the marker is there, and on trial
          with _paused_poll(storage, lease, lambda: None) as resume, \
               _poll_cannot_read(storage):
            assert resume() == LOCK_ACQUIRED, where
          assert storage.own_lock_intact(cid) and lease._on_trial
        real_disk = storage_module._transcript_on_disk
        real_settle = ConversationStorage._settle_marker
        has_read, go_on = threading.Event(), threading.Event()
        found, order = [], []

        def disk(*args):
          on_disk = real_disk(*args)
          if threading.current_thread() is writer and not has_read.is_set():
            has_read.set()
            assert go_on.wait(120)
          return on_disk

        def settle(self, entry, *args):
          if threading.current_thread() is not writer and not order:
            order.append(lease.behind)
            go_on.set()
            writer.join(20)
            order.append(lease.behind)
          return real_settle(self, entry, *args)

        writer = threading.Thread(daemon=True, target=lambda: (
          found.append(storage.write_refusal(lease))))
        during.callback(writer.join, 20)
        during.callback(go_on.set)
        during.enter_context(
          _patched(storage_module, "_transcript_on_disk", disk))
        during.enter_context(
          _patched(ConversationStorage, "_settle_marker", settle))
        writer.start()
        assert has_read.wait(20), where
        if late:
          _write_as_another_process(
            storage, cid, 90, 90, text="THEIRS", unlocks=False)
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        else:
          with _paused_poll(storage, lease, lambda: save_in_another_process(
              tmp, cid, text="THEIRS")) as resume, (
              _poll_cannot_read(storage) if blind
              else contextlib.nullcontext()):
            assert resume() == LOCK_ACQUIRED, where
        assert found == [None], (where, "it read the files too late", found)
        assert order == [not blind, False], (where, "another order", order)
        assert storage.own_lock_intact(cid) is blind, (
          where, "the marker was taken for a settled one")
        made = []
        if asked == "a write":
          refused = storage.write_under(
            lease, "the job history", lambda: made.append(True))
          assert refused == SAVE_REFUSED and made == [], (where, refused)
          why = refused.reason
        else:
          why = _refused_to_delete(storage, cid, lease=lease)
        assert "since it was opened here" in why, (where, why)
        assert _texts_on_disk(storage, cid) == ["one", "THEIRS"], where


def exercise_a_newer_look_counts_as_the_marker_is_settled():
  """A poll has put our marker back and read the files: nobody has saved.
  Another process's replace, which had stalled, goes through then, and a
  writer's look finds it before the poll decides about the marker. What the
  poll has read is out of date. The marker is taken back, so that the other one
  gets the conversation, which has the newer transcript."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    real_settle = ConversationStorage._settle_marker
    answers, found = [], []

    def settle(self, entry, lease, answer):
      if not answers:
        answers.append(answer)
        _write_as_another_process(
          storage, cid, 90, 90, text="THEIRS", unlocks=False)
        writer = threading.Thread(daemon=True, target=lambda: found.append(
          storage.write_refusal(lease)))
        writer.start()
        writer.join(20)
      return real_settle(self, entry, lease, answer)

    with _patched(ConversationStorage, "_settle_marker", settle), \
         _paused_poll(storage, lease, lambda: None) as resume:
      assert resume() == LOCK_ACQUIRED
    assert answers == [False] and found[0] is not None, (
      "another order", answers, found)
    assert lease.behind is True
    assert not storage.own_lock_intact(cid), "the marker keeps them out"
    assert "acquired" in _acquire_in_another_process(tmp, cid)
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert not storage.own_lock_intact(cid), "it was put back"
    assert storage.save(conv, lease=lease) is False
    assert _texts_on_disk(storage, cid) == ["one", "THEIRS"]


def exercise_a_look_that_is_crossed_by_a_save_or_a_load_of_ours():
  """The look holds up no save and no load of this process. One that is made
  while it reads the files makes what it has read out of date: that is no
  other process's transcript. One that came after the load is."""
  for crossed_by in ("a save", "a load", "a load, and their next save"):
    with _project() as (tmp, storage, _log), contextlib.ExitStack() as during:
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      if crossed_by == "a save":
        conv.append(_text("assistant", "two"))
        resume = during.enter_context(_stalled_save(storage, conv, lease))
      storage.clear_conversation_lock(cid)
      real_disk = storage_module._transcript_on_disk
      crossed = []

      def disk(*args):
        if crossed:
          return real_disk(*args)
        crossed.append(True)
        found = real_disk(*args)
        if crossed_by == "a save":
          assert resume() == SAVE_WRITTEN
          return found
        save_in_another_process(tmp, cid, text="THEIRS")
        storage.load(cid)
        assert lease.behind is False
        if crossed_by == "a load":
          return found
        save_in_another_process(tmp, cid, text="NEWER")
        return real_disk(*args)

      with _patched(storage_module, "_transcript_on_disk", disk):
        refused = storage.write_refusal(lease)
      assert crossed, crossed_by
      if crossed_by == "a load, and their next save":
        assert refused is not None, (crossed_by, "it has read what is newer")
        assert "since it was opened here" in refused.reason, refused.reason
      else:
        assert refused is None, (crossed_by, refused.reason)


def exercise_a_lease_given_back_during_the_look():
  """A writer's thread asks while the conversation's owner gives it back, and
  the next owner may have it by the time of the answer. That is a refusal, and
  it leaves the next owner alone."""
  for point in ("_marker_state", "_transcript_on_disk"):
    for taken_again in (False, True):
      for asked in ("a look", "a write", "a delete"):
        where = (point, taken_again, asked)
        with _project() as (tmp, storage, _log):
          conv = _conv("one")
          cid = conv.meta.id
          _status, lease = storage.first_save(conv)
          storage.clear_conversation_lock(cid)
          real = getattr(storage_module, point)
          owners = []

          def then_given_back(*args):
            found = real(*args)
            if not lease.revoked:
              storage.release_lease(lease)
              if taken_again:
                owners.append(storage.acquire_lease(cid)[1])
            return found

          with _patched(storage_module, point, then_given_back):
            if asked == "a look":
              why = storage.write_refusal(lease).reason
            elif asked == "a write":
              why = storage.write_under(lease, "the job history", None).reason
            else:
              try:
                storage.delete(cid, lease=lease)
                raise AssertionError((where, "it was deleted"))
              except Sorry as e:
                why = str(e)
          assert lease.revoked and "no longer holds" in why, (where, why)
          assert _texts_on_disk(storage, cid) == ["one"], where
          if taken_again:
            (owner,) = owners
            assert not owner.revoked and not owner.behind, where
            assert storage.own_lock_intact(cid), where
            storage.release_lease(owner)
          assert not _marker(storage, cid).exists(), where
          assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED, where


# ---- the write --------------------------------------------------------------

def exercise_a_write_is_made_for_the_holder_only():
  """Allowed, it is made once, under no lock of storage, and puts no marker
  there. Refused, it is not made, the log has one line, and the writer is told
  why."""
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    entry = _entry(storage, cid)
    made = []

    def write():
      for lock in (storage_module._order_lock, entry.write_lock,
                   entry.marker_lock):
        assert not lock.locked(), "a lock of storage is held"
      free = []
      index = storage._index_lock()
      other = threading.Thread(target=lambda: free.append(
        index.acquire(blocking=False) and index.release() is None))
      other.start()
      other.join(20)
      assert free == [True], "the index lock is held"
      made.append(True)

    _clear(log)
    assert storage.write_under(lease, "the job history", write) == SAVE_WRITTEN
    assert made == [True]
    storage.clear_conversation_lock(cid)
    assert storage.write_under(lease, "the job history", write) == SAVE_WRITTEN
    assert made == [True] * 2 and not _marker(storage, cid).exists()
    assert log.getvalue() == "", log.getvalue()

    with held_by_another_process(storage, cid):
      refused = storage.write_under(lease, "the job history", write)
    assert refused == SAVE_REFUSED and made == [True] * 2, refused
    assert "is open in another" in refused.reason, refused.reason
    assert log.getvalue() == (
      "storage: a write of the job history of conversation %s came while "
      "another live process holds the conversation; nothing was written\n"
      % cid), log.getvalue()

    # With no lease there is no telling which conversation it is of.
    _clear(log)
    refused = storage.write_under(None, "the session file", write)
    assert refused == SAVE_REFUSED and made == [True] * 2, refused
    assert "does not hold" in refused.reason, refused.reason
    assert log.getvalue() == (
      "storage: a write of the session file presented no lease; nothing was "
      "written\n"), log.getvalue()


def exercise_a_write_that_raises_is_over():
  """The writer gets its error, and storage counts the write as ended: a
  release that comes later removes the marker, and the next owner is let in."""
  for exc in (OSError(errno.ENOSPC, "no space left"), KeyboardInterrupt()):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)

      def write():
        raise exc

      try:
        storage.write_under(lease, "the job history", write)
      except (OSError, KeyboardInterrupt) as e:
        assert e is exc, repr(e)
      else:
        raise AssertionError("the error was swallowed")
      assert not lease.revoked and storage.own_lock_intact(cid)
      storage.release_lease(lease)
      assert not _marker(storage, cid).exists(), "a marker was left behind"
      assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED


def exercise_a_release_during_a_write_leaves_the_marker_to_it():
  """The lease is revoked at once, and the release waits for nothing. Until
  the write is over the marker stays, and nobody else gets the conversation,
  also in this process and also if there is no marker: what is written would
  come after what the next owner has written."""
  for marker in ("ours", "never had one"):
    for raises in (None, OSError(errno.EIO, "injected")):
      where = (marker, raises)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        if marker == "ours":
          _status, lease = storage.first_save(conv)
        else:
          save_and_release(storage, conv)
          lease = _without_a_marker(storage, cid)
        other = ConversationStorage(tmp, log=null_out())
        with _held_write(storage, lease, raises) as resume:
          releasing = threading.Thread(
            daemon=True, target=lambda: storage.release_lease(lease))
          releasing.start()
          releasing.join(20)
          assert not releasing.is_alive(), (where, "it waits for the write")
          assert lease.revoked, where
          conv.append(_text("assistant", "two"))
          assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
          refused = storage.write_under(lease, "the job history", None)
          assert "no longer holds" in refused.reason, (where, refused.reason)
          assert _marker(storage, cid).exists() == (marker == "ours"), (
            where, "the marker went while the file is written")
          for asked in (storage, other):
            assert asked.acquire_lease(cid) == (LOCK_HELD, None), (
              where, "let in while the former owner writes")
          if marker == "ours":
            assert _acquire_in_another_process(tmp, cid) == \
              "STATUS=%s LEASE=False" % LOCK_HELD, where
          assert resume() == (SAVE_WRITTEN if raises is None else raises), where
        assert not _marker(storage, cid).exists(), where
        status, second = other.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and second.has_marker, where
        assert _texts(storage.load(cid)) == ["one"], where


def exercise_the_last_of_a_save_and_a_write_removes_the_marker():
  """The lease is given back while a save is inside its replace and another
  file is written. Whichever of the two is over last removes the marker."""
  for last in ("the save", "the write"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "two"))
      with _stalled_save(storage, conv, lease) as save_ends, \
           _held_write(storage, lease) as write_ends:
        storage.release_lease(lease)
        first, second = (write_ends, save_ends) if last == "the save" \
          else (save_ends, write_ends)
        assert first() == SAVE_WRITTEN, last
        assert storage.own_lock_intact(cid), (last, "it went too early")
        assert storage.acquire_lease(cid) == (LOCK_HELD, None), last
        assert second() == SAVE_WRITTEN, last
      assert not _marker(storage, cid).exists(), last
      assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED, last


def exercise_the_last_of_two_writes_removes_the_marker():
  """Two writers of one owner write at once, each a file of its own. The one
  that is over first leaves the marker where it is, and with it the other one
  undisturbed: also after a release, and also if a poll finds meanwhile that
  the lease may not keep its marker."""
  for given_back in (True, False):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      with _held_write(storage, lease) as first_ends, \
           _held_write(storage, lease) as second_ends:
        if given_back:
          storage.release_lease(lease)
        else:
          _write_as_another_process(
            storage, cid, 90, 90, text="LATE", unlocks=False)
          assert storage.save(conv, lease=lease) is False
          assert lease.behind and storage.own_lock_intact(cid)
        assert first_ends() == SAVE_WRITTEN, given_back
        if not given_back:
          assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert storage.own_lock_intact(cid), (
          given_back, "the marker went under the second write")
        assert storage.acquire_lease(cid) == (LOCK_HELD, None), given_back
        assert second_ends() == SAVE_WRITTEN, given_back
      if not given_back:
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert not _marker(storage, cid).exists(), given_back
      storage.release_lease(lease)
      assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED, given_back


def exercise_a_write_of_another_file_is_no_save():
  """While one is made, what a comparison finds is not out of date when it is
  over, as it would be beside a save: no other look is owed. A marker of ours
  that the lease may not keep stays as long as the write lasts, and goes at the
  next look."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    with _held_write(storage, lease) as resume:
      storage.clear_conversation_lock(cid)
      save_in_another_process(tmp, cid, text="THEIRS")
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is True
      assert lease._compare_due is False, "counted as a save of ours"
      assert not _marker(storage, cid).exists(), "a marker was put there"
      assert resume() == SAVE_WRITTEN
    with _patched(storage_module, "_transcript_on_disk", None):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
  for by in ("a save", "a poll"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      with _held_write(storage, lease) as resume:
        if by == "a save":
          # Their replace was stalled, and goes through under our marker.
          _write_as_another_process(
            storage, cid, 90, 90, text="LATE", unlocks=False)
          assert storage.save(conv, lease=lease) is False
        else:
          # They save and leave just before our poll puts the marker back.
          storage.clear_conversation_lock(cid)
          with _paused_poll(storage, lease, lambda: save_in_another_process(
              tmp, cid, text="LATE")) as poll_ends:
            assert poll_ends() == LOCK_ACQUIRED
        assert lease.behind is True, by
        assert storage.own_lock_intact(cid), (
          by, "the marker was taken from under the write")
        assert resume() == SAVE_WRITTEN, by
      assert storage.own_lock_intact(cid), by
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, by
      assert not _marker(storage, cid).exists(), by
      assert _texts_on_disk(storage, cid) == ["one", "LATE"], by


# ---- the holder -------------------------------------------------------------

def exercise_a_holder_goes_by_the_first_lease_it_is_shown():
  """Its owner may have no lease yet when a writer is given the holder. From
  the first live one on it goes by that, and by no later one: what was made
  for one owner does not write for the next, though both are this process."""
  with _project() as (tmp, storage, log):
    conv, another = _conv("one"), _conv("x")
    cid = conv.meta.id
    save_and_release(storage, conv)
    _status, of_another = storage.first_save(another)
    _status, given_back = storage.acquire_lease(cid)
    storage.release_lease(given_back)
    shown, made = [None], []
    holder = storage.holder(cid, lambda: shown[0])
    assert holder.conv_id == cid

    def refused(why, logged="presented no lease"):
      del made[:]
      _clear(log)
      for told in (holder.refusal(), holder.write(
          "the job history", lambda: made.append(True))):
        assert told == SAVE_REFUSED and why in told.reason, (why, told)
      assert made == []
      assert log.getvalue() == (
        "storage: a write of the job history of conversation %s %s; nothing "
        "was written\n" % (cid, logged)), log.getvalue()

    def allowed(holder):
      del made[:]
      assert holder.refusal() is None
      assert holder.write(
        "the job history", lambda: made.append(True)) == SAVE_WRITTEN
      assert made == [True]

    refused("does not hold")
    shown[0] = of_another
    refused("does not hold")
    assert not of_another.revoked
    shown[0] = given_back               # before it was ever shown
    refused("does not hold")
    _status, lease = storage.acquire_lease(cid)
    shown[0] = lease
    allowed(holder)
    shown[0] = None                     # what it goes by is not asked again
    allowed(holder)
    over = ("no longer holds", "presented a lease that is no longer the "
            "conversation's")
    storage.release_lease(lease)
    refused(*over)
    _status, later = storage.acquire_lease(cid)
    shown[0] = later
    refused(*over)
    allowed(storage.holder(cid, lambda: shown[0]))
    refused(*over)


def exercise_a_holder_belongs_to_the_owner_it_was_made_for():
  """A writer that was given its holder under one lease, and had nothing to
  write while that lasted, does not write under the next one."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    owner = [storage.first_save(conv)[1]]
    holder = storage.holder(cid, lambda: owner[0])
    storage.release_lease(owner[0])
    owner[0] = storage.acquire_lease(cid)[1]
    refused = holder.write("the job history", lambda: None)
    assert refused == SAVE_REFUSED, "it writes under the next owner's lease"
    assert "no longer holds" in refused.reason, refused.reason
    assert storage.holder(cid, lambda: owner[0]).refusal() is None


def exercise_a_holder_keeps_the_lease_that_came_first():
  """Two threads ask at once. One is shown the owner's lease, which is given
  back just after, and the other one the next owner's. The holder goes by the
  one it took first."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    save_and_release(storage, conv)
    calls = []

    def lease_of():
      calls.append(True)
      if len(calls) == 1:                # the holder is made
        return None
      if len(calls) == 2:                # the slower thread asks
        assert holder.refusal() is None  # the other one, from here to the end
        storage.release_lease(first)
        return storage.acquire_lease(cid)[1]
      return first

    holder = storage.holder(cid, lease_of)
    _status, first = storage.acquire_lease(cid)
    refused = holder.refusal()
    assert len(calls) == 3, calls
    assert refused is not None, "it went over to the next owner's lease"
    assert "no longer holds" in refused.reason, refused.reason


def exercise_a_holder_with_no_owner_writes_nothing():
  """For a writer that is made for nobody: it may read, and never writes."""
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    _status, _lease = storage.first_save(conv)
    holder = storage.holder(conv.meta.id, None)
    assert "does not hold" in holder.refusal().reason
    assert holder.write("the job history", None) == SAVE_REFUSED
    assert "presented no lease" in log.getvalue(), log.getvalue()


# ---- one file, as storage writes its own ------------------------------------

def exercise_a_json_file_is_replaced_in_one_piece():
  """The file is the old one or the new one, whoever reads it and whatever
  fails, and nothing is left beside it."""
  with _project() as (tmp, _storage, _log):
    target = tmp / "jobs.json"
    for path, doc in ((str(target), {"a": [1]}), (target, {"b": "\u00e9"})):
      storage_module.atomic_write_json(path, doc)
      assert target.read_text(encoding="utf-8") == json.dumps(doc, indent=2)
      assert os.listdir(str(tmp)) == ["jobs.json"]
    kept = target.read_bytes()

    def failing(tmp_path, path):
      raise OSError(errno.EIO, "injected")

    for fault, doc, patch, exc in (
        ("the write", {"c": object()}, contextlib.nullcontext(), TypeError),
        ("the replace", {"c": 1},
         _patched(storage_module, "_atomic_replace", failing), OSError)):
      with patch:
        try:
          storage_module.atomic_write_json(target, doc)
        except exc:
          pass
        else:
          raise AssertionError("%s did not fail" % fault)
      assert target.read_bytes() == kept, fault
      assert os.listdir(str(tmp)) == ["jobs.json"], fault


def exercise_a_json_file_is_for_its_owner_only():
  if os.name != "posix":
    print("Skipped: exercise_a_json_file_is_for_its_owner_only: "
          "needs POSIX permissions")
    return
  with _project() as (tmp, _storage, _log):
    target = tmp / "jobs.json"
    target.write_text("{}")
    os.chmod(str(target), 0o644)
    storage_module.atomic_write_json(target, {"a": 1})
    assert stat.S_IMODE(target.stat().st_mode) == 0o600, \
      oct(target.stat().st_mode)


# ---- deleting ---------------------------------------------------------------

def exercise_a_delete_takes_the_conversation_for_itself():
  """Nobody has the conversation: it is held for as long as it is removed, and
  is nobody's afterward. So it is if no marker can be written."""
  for marker in ("can be written", "cannot be written"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      other = ConversationStorage(tmp, log=null_out())
      real_rmtree = shutil.rmtree
      seen = []

      def rmtree(path, *args, **kwargs):
        if Path(str(path)).name == cid:
          seen.append((storage.own_lock_intact(cid), other.acquire_lease(cid)))
        return real_rmtree(path, *args, **kwargs)

      with _patched(shutil, "rmtree", rmtree), (
          _no_marker() if marker == "cannot be written"
          else contextlib.nullcontext()):
        storage.delete(cid)
      assert seen == [(marker == "can be written", (LOCK_HELD, None))], seen
      assert not storage.conv_dir(cid).exists(), marker
      assert storage.list_conversations() == [], marker
      entry = _entry(storage, cid)
      assert entry.lease is None and entry.claim is None, marker
      # The same id can be used again.
      status, lease = other.first_save(conv)
      assert status == LOCK_ACQUIRED and lease.has_marker, marker
      assert _texts(storage.load(cid)) == ["one"], marker


def exercise_the_marker_is_the_last_to_be_deleted():
  """Removing many files takes its time. As long as one is there the marker is,
  so that nobody opens what is left of the conversation."""
  for by in ("anybody", "the holder"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      image = storage.store_attachment(cid, b"\x89PNG not really", "image/png")
      for name in ("aaa.json", "zzz.json"):
        (storage.conv_dir(cid) / name).write_text("{}")
      if by == "anybody":
        storage.release_lease(lease)
      real_unlink = os.unlink
      inside, go_on, left, failed = (
        threading.Event(), threading.Event(), [], [])

      def unlink(path, *args, **kwargs):
        name = os.path.basename(str(path))
        if threading.current_thread() is removal:
          if name == image.path:
            inside.set()
            assert go_on.wait(120)
          if name == "aaa.json":         # gone when its turn comes
            real_unlink(path, *args, **kwargs)
          if name == ".open":
            left.append(sorted(os.listdir(str(storage.conv_dir(cid)))))
        return real_unlink(path, *args, **kwargs)

      def remove():
        try:
          storage.delete(cid, **({} if by == "anybody" else {"lease": lease}))
        except Exception as e:
          failed.append(e)

      removal = threading.Thread(target=remove, daemon=True)
      with _patched(os, "unlink", unlink):
        removal.start()
        try:
          assert inside.wait(20), (by, failed)
          assert storage.own_lock_intact(cid), (
            by, "the marker went before the files")
          assert _acquire_in_another_process(tmp, cid) == \
            "STATUS=%s LEASE=False" % LOCK_HELD, by
          assert storage.acquire_lease(cid) == (LOCK_HELD, None), by
        finally:
          go_on.set()
          removal.join(20)
      assert not removal.is_alive() and failed == [], (by, failed)
      assert left == [[".open"]], (by, left)
      assert not storage.conv_dir(cid).exists(), by


def exercise_a_conversation_that_somebody_has_is_not_deleted():
  """The user is told who has it: this program, or another one."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    for asked in (storage, ConversationStorage(tmp, log=null_out())):
      said = _refused_to_delete(asked, cid)
      assert "in use in this phenix.agent" in said, said
      assert cid in said and "another" not in said, said
    assert not lease.revoked and storage.own_lock_intact(cid)
    assert storage.save(conv, lease=lease) is True
    storage.release_lease(lease)
    with held_by_another_process(storage, cid):
      said = _refused_to_delete(storage, cid)
      assert "open in another phenix.agent" in said, said
      assert cid in said and "this phenix.agent" not in said, said
      with _unreadable_marker():
        said = _refused_to_delete(storage, cid)
        assert "lock file (.open) cannot be read" in said, said
    # The one that had it is gone.
    storage.delete(cid)
    assert not storage.conv_dir(cid).exists()


def exercise_a_delete_that_fails_leaves_the_conversation_to_nobody():
  """A file in it is in use, or the index cannot be written. The user gets the
  error, and can try again, or open what is left."""
  for fault in ("the directory", "the index"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)

      def failing(*args, **kwargs):
        raise OSError(errno.EIO, "injected")

      with _patched(shutil, "rmtree", failing) if fault == "the directory" \
           else _patched(ConversationStorage, "_write_index", failing):
        try:
          storage.delete(cid)
        except OSError as e:
          assert "injected" in str(e), (fault, e)
        else:
          raise AssertionError("the failure was swallowed")
      assert storage.conv_dir(cid).exists() == (fault == "the directory")
      assert not _marker(storage, cid).exists(), fault
      assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED, fault


def exercise_what_is_no_conversation_is_not_taken_to_be_deleted():
  """An id with no directory, one that is no id, and that of a read-only
  transcript are refused before the conversation is asked for. Nothing is made
  for them."""
  with _project() as (tmp, storage, _log):
    with _patched(ConversationStorage, "acquire_lease", None):
      for cid, words in (("c1", "not found"), ("c1~sa_1", "read-only"),
                         ("../c1", "Unsafe")):
        assert words in _refused_to_delete(storage, cid), cid
      assert not (tmp / ".phenix_agent").exists()
  # Neither is a lease that somebody presents asked about.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    _status, lease = storage.first_save(conv)
    for cid, words in (("c1", "not found"),
                       (conv.meta.id + "~sa_1", "read-only")):
      assert words in _refused_to_delete(storage, cid, lease=lease), cid


def exercise_a_holder_deletes_its_own_conversation():
  """It presents its lease, which stays live until it is given back: the
  conversation is not there then, and is not made again for that."""
  with _project() as (tmp, storage, _log):
    conv, another = _conv("one"), _conv("x")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    _status, of_another = storage.first_save(another)
    said = _refused_to_delete(storage, cid, lease=of_another)
    assert "no longer holds the conversation" in said, said
    storage.delete(cid, lease=lease)
    assert not storage.conv_dir(cid).exists()
    assert [m.id for m in storage.list_conversations()] == [another.meta.id]
    assert not lease.revoked
    assert storage.acquire_lease(cid) == (LOCK_HELD, None)
    storage.release_lease(lease)
    assert not storage.conv_dir(cid).exists()
    assert storage.first_save(conv)[0] == LOCK_ACQUIRED


def exercise_a_holder_deletes_only_what_it_may_write():
  """It lost the conversation to somebody who has saved it since, or has it
  still; or it gave it back, and the next owner has it by now."""
  for case, words in (("behind", "since it was opened here"),
                      ("held", "open in another phenix.agent"),
                      ("revoked", "no longer holds the conversation"),
                      ("a later owner", "no longer holds the conversation")):
    with _project() as (tmp, storage, _log), contextlib.ExitStack() as during:
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      if case == "behind":
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, text="THEIRS")
      elif case == "held":
        during.enter_context(held_by_another_process(storage, cid))
      else:
        storage.release_lease(lease)
        if case == "a later owner":
          storage.acquire_lease(cid)
      said = _refused_to_delete(storage, cid, lease=lease)
      assert words in said and cid in said, (case, said)


def exercise_a_release_during_a_delete_by_the_holder():
  """A run that ends leaves a removal behind that does not return, and gives
  the conversation back. Nobody gets it while it is being removed."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    inside, go_on, done = threading.Event(), threading.Event(), []
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kwargs):
      if threading.current_thread() is removal:
        inside.set()
        assert go_on.wait(120)
      return real_rmtree(path, *args, **kwargs)

    def remove():
      storage.delete(cid, lease=lease)
      done.append(True)

    removal = threading.Thread(target=remove, daemon=True)
    with _patched(shutil, "rmtree", rmtree):
      removal.start()
      try:
        assert inside.wait(20)
        storage.release_lease(lease)
        assert lease.revoked and storage.own_lock_intact(cid)
        assert storage.acquire_lease(cid) == (LOCK_HELD, None)
      finally:
        go_on.set()
        removal.join(20)
    assert done == [True] and not storage.conv_dir(cid).exists()
    assert storage.first_save(conv)[0] == LOCK_ACQUIRED


def exercise():
  exercise_the_look_says_what_a_save_would_say()
  exercise_what_lasts_is_not_called_passing_for_an_unreadable_marker()
  exercise_the_look_allows_the_holder()
  exercise_the_look_changes_nothing()
  exercise_the_look_reads_the_transcript_only_when_that_is_owed()
  exercise_a_look_beside_a_poll_that_puts_the_marker_back()
  exercise_an_older_look_does_not_settle_the_marker()
  exercise_a_newer_look_counts_as_the_marker_is_settled()
  exercise_a_look_that_is_crossed_by_a_save_or_a_load_of_ours()
  exercise_a_lease_given_back_during_the_look()
  exercise_a_write_is_made_for_the_holder_only()
  exercise_a_write_that_raises_is_over()
  exercise_a_release_during_a_write_leaves_the_marker_to_it()
  exercise_the_last_of_a_save_and_a_write_removes_the_marker()
  exercise_the_last_of_two_writes_removes_the_marker()
  exercise_a_write_of_another_file_is_no_save()
  exercise_a_holder_goes_by_the_first_lease_it_is_shown()
  exercise_a_holder_belongs_to_the_owner_it_was_made_for()
  exercise_a_holder_keeps_the_lease_that_came_first()
  exercise_a_holder_with_no_owner_writes_nothing()
  exercise_a_json_file_is_replaced_in_one_piece()
  exercise_a_json_file_is_for_its_owner_only()
  exercise_a_delete_takes_the_conversation_for_itself()
  exercise_the_marker_is_the_last_to_be_deleted()
  exercise_a_conversation_that_somebody_has_is_not_deleted()
  exercise_a_delete_that_fails_leaves_the_conversation_to_nobody()
  exercise_what_is_no_conversation_is_not_taken_to_be_deleted()
  exercise_a_holder_deletes_its_own_conversation()
  exercise_a_holder_deletes_only_what_it_may_write()
  exercise_a_release_during_a_delete_by_the_holder()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

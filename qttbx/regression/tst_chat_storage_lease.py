"""Ownership of a conversation is a lease.

The marker on disk names a process, so it cannot tell two owners in one
process apart. Storage keeps a table for the whole process with at most one
live lease for each conversation, whichever storage object asked. A lease is
what a writer presents, and what a release names.
"""

import contextlib
import errno
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

from libtbx.utils import format_cpu_times, null_out, Sorry
from qttbx.regression.chat_test_support import (
  held_by_another_process, hold_conversation, save_and_release,
  save_in_another_process)
from qttbx.widgets.chat.agent.conversation import (
  ContentBlock, Conversation, Message, now)
from qttbx.widgets.chat.agent import storage as storage_module
from qttbx.widgets.chat.agent.storage import (
  ConversationStorage, LOCK_ACQUIRED, LOCK_HELD, LOCK_UNAVAILABLE,
  SAVE_REFUSED, SAVE_WRITTEN)
from qttbx.widgets.chat.agent.turn import (
  COMMITTED, FAILED, KIND_FINISHED, NOT_APPLICABLE, Turn, TurnOutcome)


def _text(role, text):
  return Message(role=role, timestamp=now(),
                 content=[ContentBlock(type="text", data={"text": text})])


def _conv(*texts, title="t"):
  conv = Conversation.new(profile_name="p", model="m", title=title)
  for i, text in enumerate(texts):
    conv.append(_text("user" if i % 2 == 0 else "assistant", text))
  return conv


def _texts(conv):
  return [m.content[0].data["text"] for m in conv.messages]


@contextlib.contextmanager
def _project():
  tmp = tempfile.mkdtemp()
  log = io.StringIO()
  try:
    yield Path(tmp), ConversationStorage(Path(tmp), log=log), log
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _patched(owner, name, replacement):
  original = getattr(owner, name)
  setattr(owner, name, replacement)
  try:
    yield original
  finally:
    setattr(owner, name, original)


def _marker(storage, conv_id):
  return storage.conv_dir(conv_id) / ".open"


def _no_marker(code=errno.ENOSPC):
  """While this lasts no marker can be written, for this reason: a passing
  one, or with ``EACCES`` that of a directory that cannot be written."""
  return _patched(ConversationStorage, "_publish_marker",
                  lambda self, p: OSError(code, "injected"))


@contextlib.contextmanager
def _denied():
  """While this lasts nothing can be written, as in a directory with no write
  permission, on every platform and for every user."""

  def denied(*args, **kwargs):
    raise PermissionError(errno.EACCES, "injected")

  with _no_marker(errno.EACCES), \
       _patched(storage_module, "_write_tmp", denied):
    yield


def _turn(storage, lease, conv):
  """A running turn on ``conv`` that saves in ``storage``."""
  turn = Turn(conv.meta.id)
  turn.bind(conversation=conv, storage=storage, lease=lease)
  return turn


def _settled(turn):
  turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
  return turn.settle()


_ACQUIRE_ELSEWHERE = """
import sys
from pathlib import Path
from libtbx.utils import null_out
from qttbx.widgets.chat.agent.storage import ConversationStorage
storage = ConversationStorage(Path(sys.argv[1]), log=null_out())
status, lease = storage.acquire_lease(sys.argv[2])
print("STATUS=%s LEASE=%s" % (status, lease is not None))
"""


def _acquire_in_another_process(tmp, conv_id):
  """What a writer in another process is told when it asks for the
  conversation. It exits at once, so a marker it took is stale afterward."""
  out = subprocess.run(
    [sys.executable, "-c", _ACQUIRE_ELSEWHERE, str(tmp), conv_id],
    capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
  assert "STATUS=" in out.stdout, (out.stdout, out.stderr)
  return out.stdout.strip().splitlines()[-1]


def _deleted_by_another_process(storage, conv_id):
  """What is left of a conversation that another process deletes while this one
  holds it: nothing on disk, and nobody here is told."""
  shutil.rmtree(str(storage.conv_dir(conv_id)))


def _spawn_live_process():
  return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


def exercise_a_lease_comes_with_the_marker():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    status, lease = storage.acquire_lease(conv.meta.id)
    assert status == LOCK_ACQUIRED and lease is not None
    assert lease.conv_id == conv.meta.id
    assert lease.has_marker and not lease.unwritable and not lease.revoked
    assert _marker(storage, conv.meta.id).read_text().startswith(
      "%d@" % os.getpid())
    assert storage.own_lock_intact(conv.meta.id)


def exercise_one_owner_in_a_process():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    _status, lease = storage.acquire_lease(conv.meta.id)
    # The same object asking again, and another object on the same project,
    # are told what another process would be told.
    assert storage.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
    other = ConversationStorage(tmp, log=null_out())
    assert other.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
    storage.release_lease(lease)
    assert lease.revoked
    assert not _marker(storage, conv.meta.id).exists()
    status, second = other.acquire_lease(conv.meta.id)
    assert status == LOCK_ACQUIRED and second is not lease
    assert _marker(storage, conv.meta.id).exists()


def exercise_two_spellings_of_one_project_have_one_owner():
  """Where the file system takes two spellings for one directory, storage
  objects opened with each meet in one entry of the lease table. Where it
  does not, they are two projects, and nothing is left to test."""
  two_projects = []
  for first_name, second_name in (("Project", "pROJECT"),
                                  ("caf\u00e9", "cafe\u0301")):
    with _project() as (tmp, _storage, _log):
      (tmp / first_name).mkdir()
      one_directory = (tmp / second_name).exists()
      if not one_directory:
        (tmp / second_name).mkdir()
      first = ConversationStorage(tmp / first_name, log=null_out())
      second = ConversationStorage(tmp / second_name, log=null_out())
      where = (first_name, second_name, one_directory)
      conv = _conv("one")
      status, lease = first.first_save(conv)
      assert status == LOCK_ACQUIRED, where
      if not one_directory:
        assert second.acquire_lease(conv.meta.id)[0] == LOCK_ACQUIRED, where
        assert not (tmp / second_name / ".phenix_agent" / "index.json").exists()
        two_projects.append(ascii((first_name, second_name)))
        continue
      assert second.acquire_lease(conv.meta.id) == (LOCK_HELD, None), \
        ("two live leases on one conversation", where)
      assert second._index_lock() is first._index_lock(), where
      # The order is shared as well, and so is the way back.
      assert second.issue_snapshot(conv.meta.id) == \
        first.issue_snapshot(conv.meta.id) - 1
      first.release_lease(lease)
      status, lease = second.acquire_lease(conv.meta.id)
      assert status == LOCK_ACQUIRED, where
      assert first.acquire_lease(conv.meta.id) == (LOCK_HELD, None), where
      assert _marker(first, conv.meta.id).exists(), where
      # Where a path keeps its case, the names alone decide nothing: the file
      # system is asked. On Windows ``normcase`` folds case, and two names that
      # differ in nothing else are one name before that question comes up.
      one_name = (os.path.normcase(first_name)
                  == os.path.normcase(second_name))
      with _patched(os.path, "samefile", lambda a, b: False):
        apart = ConversationStorage(tmp / second_name, log=null_out())
        assert (apart._index_lock() is first._index_lock()) == one_name, where
  if two_projects:
    print("Skipped: exercise_two_spellings_of_one_project_have_one_owner: "
          "this file system has two directories for %s"
          % " and for ".join(two_projects))


def exercise_nobody_is_let_in_while_a_lease_is_being_taken():
  """Taking the marker is file I/O and runs under no lock. An owner that is
  still at it, with the marker not yet written or just written, keeps every
  other one in the process out: the marker names the process, so it would
  tell the second one that the conversation is its own."""
  for paused_at in ("before the marker", "after the marker"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      other = ConversationStorage(tmp, log=null_out())
      inside = threading.Event()
      go_on = threading.Event()
      real_take = ConversationStorage._take_marker

      def held_take(self, conv_id):
        if threading.current_thread().name != "first":
          return real_take(self, conv_id)
        taken = None
        if paused_at == "after the marker":
          taken = real_take(self, conv_id)
        inside.set()
        assert go_on.wait(60)
        return taken if taken is not None else real_take(self, conv_id)

      results = []
      with _patched(ConversationStorage, "_take_marker", held_take):
        first = threading.Thread(
          name="first", daemon=True,
          target=lambda: results.append(storage.acquire_lease(conv.meta.id)))
        first.start()
        try:
          assert inside.wait(10)
          assert _marker(storage, conv.meta.id).exists() == (
            paused_at == "after the marker")
          for asked in (storage, other):
            assert asked.acquire_lease(conv.meta.id) == (LOCK_HELD, None), \
              ("a second owner was let in", paused_at)
        finally:
          go_on.set()
          first.join(10)
        assert not first.is_alive()
      # The refusals took nothing from the first owner.
      (status, lease), = results
      assert status == LOCK_ACQUIRED and lease.has_marker, (paused_at, status)
      assert other.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
      assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
      storage.release_lease(lease)
      assert other.acquire_lease(conv.meta.id)[0] == LOCK_ACQUIRED


def exercise_a_release_with_an_older_lease_does_nothing():
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    _status, first = storage.acquire_lease(conv.meta.id)
    storage.release_lease(first)
    other = ConversationStorage(tmp, log=null_out())
    _status, second = other.acquire_lease(conv.meta.id)
    storage.release_lease(first)        # a release that runs late
    assert not second.revoked
    assert _marker(storage, conv.meta.id).exists(), \
      "a late release removed the marker of the owner that came after"
    assert other.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
    assert "lease" in log.getvalue(), log.getvalue()
    storage.release_lease(None)         # nothing to release: harmless
    assert _marker(storage, conv.meta.id).exists()


def exercise_our_own_marker_with_no_live_lease_is_taken_again():
  """A marker that names this process does not keep it out. One can be left
  on disk with no lease behind it by a release that could not remove it, and
  by an earlier process that had the same id."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    marker = _marker(storage, conv.meta.id)
    ours = "%d@%s\n" % (os.getpid(), storage_module._HOSTNAME)
    _status, first = storage.acquire_lease(conv.meta.id)
    real_unlink = Path.unlink

    def blocked(path, *args, **kwargs):
      if path.name == ".open":
        raise PermissionError(errno.EACCES, "injected")
      return real_unlink(path, *args, **kwargs)

    with _patched(Path, "unlink", blocked):
      storage.release_lease(first)
    assert first.revoked and marker.read_text() == ours, \
      "the marker was to stay behind"
    status, second = storage.acquire_lease(conv.meta.id)
    assert status == LOCK_ACQUIRED, (
      "after a release that left the marker", status)
    assert second is not first and second.has_marker
    assert storage.save_snapshot(conv, lease=second) == SAVE_WRITTEN
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    storage.release_lease(second)
    assert not marker.exists()

    # The same marker where this process has held nothing.
    other = _conv("two")
    marker = _marker(storage, other.meta.id)
    marker.parent.mkdir(parents=True)
    marker.write_text(ours, encoding="utf-8")
    later = ConversationStorage(tmp, log=null_out())
    assert not later.is_conversation_locked_by_other(other.meta.id)
    status, lease = later.acquire_lease(other.meta.id)
    assert status == LOCK_ACQUIRED, ("a marker of an earlier process", status)
    assert lease.has_marker and marker.read_text() == ours
    assert later.save_snapshot(other, lease=lease) == SAVE_WRITTEN
    assert _texts(later.load(other.meta.id)) == ["two"]


def exercise_a_conversation_held_elsewhere_gives_no_lease():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    save_and_release(storage, conv)
    proc = _spawn_live_process()
    try:
      _marker(storage, conv.meta.id).write_text(
        "%d\n" % proc.pid, encoding="utf-8")
      assert storage.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
      # Nothing of ours is left in the table by the refusal.
      _marker(storage, conv.meta.id).unlink()
      status, lease = storage.acquire_lease(conv.meta.id)
      assert status == LOCK_ACQUIRED and lease is not None
    finally:
      proc.kill()
      proc.wait()


def exercise_a_directory_that_cannot_be_written_gives_a_lease_and_no_marker():
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_a_directory_that_cannot_be_written_gives_a_lease_"
          "and_no_marker: needs POSIX permissions and a user other than root")
    return
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    save_and_release(storage, conv)
    d = storage.conv_dir(conv.meta.id)
    mode = d.stat().st_mode
    os.chmod(d, 0o500)
    try:
      status, lease = storage.acquire_lease(conv.meta.id)
      assert status == LOCK_ACQUIRED and lease is not None
      assert lease.unwritable and not lease.has_marker
      assert not _marker(storage, conv.meta.id).exists()
      storage.release_lease(lease)      # nothing to remove; no error
    finally:
      os.chmod(d, mode)


def exercise_a_transient_failure_gives_a_lease_with_the_warning_status():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")

    def no_space(self, p):
      return OSError(errno.ENOSPC, "no space")

    with _patched(ConversationStorage, "_publish_marker", no_space):
      status, lease = storage.acquire_lease(conv.meta.id)
    assert status == LOCK_UNAVAILABLE and lease is not None
    assert not lease.has_marker and not lease.unwritable


def exercise_every_write_presents_its_lease():
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    # No lease: refused, and nothing appears, not even a directory.
    assert storage.save(conv) is False
    assert storage.save_snapshot(conv) == SAVE_REFUSED
    assert not (tmp / ".phenix_agent").exists()
    assert "lease" in log.getvalue()
    _status, lease = storage.acquire_lease(conv.meta.id)
    assert storage.save(conv, lease=lease) is True
    # The lease of another conversation is no lease on this one.
    other = _conv("x")
    _status, other_lease = storage.acquire_lease(other.meta.id)
    conv.append(_text("assistant", "two"))
    assert storage.save_snapshot(conv, lease=other_lease) == SAVE_REFUSED
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    # A revoked lease: refused.
    storage.release_lease(lease)
    assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    assert sorted(str(p) for p in tmp.rglob("*.tmp")) == []
    # It makes nothing on disk either: a conversation deleted since then does
    # not come back as an empty directory.
    storage.delete(conv.meta.id)
    before = sorted(str(p) for p in tmp.rglob("*"))
    assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
    assert not storage.conv_dir(conv.meta.id).exists(), \
      "a refused save made the conversation's directory"
    assert sorted(str(p) for p in tmp.rglob("*")) == before


def exercise_storage_always_enforces_the_lease():
  """No storage lets a writer do without a lease. ``require_marker`` says so
  where a storage is built, and can say nothing else."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    assert storage.save(conv) is False
    assert storage.save_snapshot(conv) == SAVE_REFUSED
    assert not (tmp / ".phenix_agent").exists()
    try:
      ConversationStorage(tmp, log=null_out(), require_marker=False)
    except ValueError as e:
      assert "only by the holder of its marker" in str(e), e
      assert "was removed" in str(e), e
    else:
      raise AssertionError("a storage that does not enforce the lease")
    said = ConversationStorage(tmp, log=null_out(), require_marker=True)
    assert said.save(conv) is False
    _status, lease = said.acquire_lease(conv.meta.id)
    assert said.save(conv, lease=lease) is True


def exercise_a_lease_is_checked_against_the_marker_at_the_replace():
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    _status, lease = storage.acquire_lease(conv.meta.id)
    assert storage.save(conv, lease=lease) is True
    marker = _marker(storage, conv.meta.id)
    proc = _spawn_live_process()
    try:
      # Another live process holds the marker now: the write is refused.
      marker.write_text("%d\n" % proc.pid, encoding="utf-8")
      conv.append(_text("assistant", "two"))
      assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
      assert _texts(storage.load(conv.meta.id)) == ["one"]
      # A marker that cannot be read counts as held.
      marker.unlink()
      with _patched(storage_module, "_marker_state",
                    lambda p: storage_module._MARKER_UNREADABLE):
        assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
      # No marker at all (an explicit Unlock elsewhere): the table still
      # names this owner, and nobody else has taken the conversation. The save
      # is made, and puts the marker back.
      assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
      assert storage.own_lock_intact(conv.meta.id)
      assert _texts(storage.load(conv.meta.id)) == ["one", "two"]
    finally:
      proc.kill()
      proc.wait()


def exercise_a_lease_without_a_marker_is_checked_against_the_one_on_disk():
  """An owner whose marker could not be written goes on, and saves. Once
  another live process has taken the conversation it is refused like an owner
  whose marker was replaced, and the other's transcript stays."""
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    with _no_marker():
      status, lease = storage.acquire_lease(conv.meta.id)
      assert status == LOCK_UNAVAILABLE and not lease.has_marker
      # No marker on disk, and none to be had: the lease alone decides.
      assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
      assert not lease.has_marker
      assert not _marker(storage, conv.meta.id).exists()
    conv.append(_text("assistant", "two"))
    with held_by_another_process(storage, conv.meta.id) as marker:
      held = marker.read_text()
      assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED, \
        "saved over a conversation another live process holds"
      assert _texts(storage.load(conv.meta.id)) == ["one"]
      # The poll finds the other holder. The lease stays, and so does the
      # refusal.
      assert storage.defend_lease(lease) == LOCK_HELD
      assert not lease.revoked and not lease.has_marker
      assert storage.save(conv, lease=lease) is False
      assert _texts(storage.load(conv.meta.id)) == ["one"]
      assert marker.read_text() == held
      assert "nothing was written" in log.getvalue(), log.getvalue()
    # The other holder is gone: the next poll publishes the marker.
    assert storage.defend_lease(lease) == LOCK_ACQUIRED and lease.has_marker
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
    assert _texts(storage.load(conv.meta.id)) == ["one", "two"]


def exercise_a_lease_without_a_marker_is_refused_by_an_unreadable_one():
  """A marker that is there and cannot be read may be another process's."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    with _no_marker():
      _status, lease = storage.acquire_lease(conv.meta.id)
      with _patched(storage_module, "_marker_state",
                    lambda p: storage_module._MARKER_UNREADABLE):
        assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
      assert not lease.has_marker
    assert not (storage.conv_dir(conv.meta.id) / "messages.json").exists()
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN


def exercise_a_lease_from_an_unwritable_directory_is_checked_as_well():
  """A lease taken where nothing could be written has no marker. Once the
  directory can be written again, another process may take the conversation
  first, and then the first owner is refused like any other."""
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_a_lease_from_an_unwritable_directory_is_checked_"
          "as_well: needs POSIX permissions and a user other than root")
    return
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    save_and_release(storage, conv)
    d = storage.conv_dir(conv.meta.id)
    marker = _marker(storage, conv.meta.id)
    mode = d.stat().st_mode
    os.chmod(d, 0o500)
    try:
      status, lease = storage.acquire_lease(conv.meta.id)
      assert status == LOCK_ACQUIRED and lease.unwritable
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, "nobody else has it"
      assert lease.unwritable and not lease.has_marker
    finally:
      os.chmod(d, mode)
    conv.append(_text("assistant", "two"))
    with held_by_another_process(storage, conv.meta.id):
      held = marker.read_text()
      assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED, \
        "saved over a conversation another live process holds"
      assert _texts(storage.load(conv.meta.id)) == ["one"]
      assert storage.defend_lease(lease) == LOCK_HELD
      assert marker.read_text() == held and not lease.revoked
      # A marker that cannot be read may be another's: no save, and no
      # demotion either.
      with _patched(storage_module, "_marker_state",
                    lambda p: storage_module._MARKER_UNREADABLE):
        assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
    # The other one is gone. The next poll publishes the owner's marker: the
    # directory can be written by now.
    assert not lease.unwritable and not lease.has_marker
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert storage.own_lock_intact(conv.meta.id) and lease.has_marker
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
    assert _texts(storage.load(conv.meta.id)) == ["one", "two"]


def exercise_a_revoked_lease_takes_its_numbers_with_it():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    _status, lease = storage.acquire_lease(conv.meta.id)
    storage.save(conv, lease=lease)
    late = storage.issue_snapshot(conv.meta.id)
    storage.release_lease(lease)
    _status, successor = storage.acquire_lease(conv.meta.id)
    stale = Conversation(meta=conv.meta,
                         messages=conv.messages + [_text("assistant", "late")])
    # Even with the successor's lease in hand, a number issued under the
    # revoked one is below the floor.
    assert storage.save_snapshot(
      stale, snapshot=late, lease=successor) == SAVE_REFUSED
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    assert storage.save(conv, lease=successor) is True


def exercise_two_owners_in_one_process_and_one_outside():
  with _project() as (tmp, a, _log):
    b = ConversationStorage(tmp, log=null_out())
    conv = _conv("one")
    _status, lease_a = a.acquire_lease(conv.meta.id)
    assert a.save(conv, lease=lease_a) is True
    assert b.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
    assert _acquire_in_another_process(tmp, conv.meta.id) == \
      "STATUS=%s LEASE=False" % LOCK_HELD

    # A's release is asked for while one of A's writes is inside a replace.
    inside = threading.Event()
    go_on = threading.Event()
    real_replace = storage_module._atomic_replace

    def held_replace(tmp_path, path):
      if threading.current_thread().name == "a-write" \
         and Path(str(path)).name == "messages.json":
        inside.set()
        assert go_on.wait(60)
      return real_replace(tmp_path, path)

    conv.append(_text("assistant", "two"))
    results = []
    with _patched(storage_module, "_atomic_replace", held_replace):
      writer = threading.Thread(
        name="a-write",
        target=lambda: results.append(a.save_snapshot(conv, lease=lease_a)))
      writer.start()
      assert inside.wait(10)
      a.release_lease(lease_a)          # returns: it does not wait for the write
      assert lease_a.revoked
      assert _marker(a, conv.meta.id).exists(), \
        "the marker went while a write of the conversation was in progress"
      assert b.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
      assert _acquire_in_another_process(tmp, conv.meta.id) == \
        "STATUS=%s LEASE=False" % LOCK_HELD
      go_on.set()
      writer.join(10)
      assert not writer.is_alive()
    assert results == [SAVE_WRITTEN], results
    # The write returned and took the marker with it.
    assert not _marker(a, conv.meta.id).exists()
    status, lease_b = b.acquire_lease(conv.meta.id)
    assert status == LOCK_ACQUIRED and lease_b is not None
    loaded = b.load(conv.meta.id)
    loaded.append(_text("user", "three, by b"))
    assert b.save(loaded, lease=lease_b) is True

    # A's release is replayed, and a stale write by A is tried.
    a.release_lease(lease_a)
    conv.append(_text("user", "three, by a"))
    assert a.save_snapshot(conv, lease=lease_a) == SAVE_REFUSED
    assert not lease_b.revoked
    assert _marker(b, conv.meta.id).exists()
    assert _texts(b.load(conv.meta.id)) == ["one", "two", "three, by b"]
    assert _acquire_in_another_process(tmp, conv.meta.id) == \
      "STATUS=%s LEASE=False" % LOCK_HELD


def exercise_a_holder_defends_its_lease():
  """What the window's poll asks every two seconds: is the marker behind
  this lease still ours, and if not, can it be put back?"""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    _status, lease = storage.acquire_lease(conv.meta.id)
    storage.save(conv, lease=lease)
    marker = _marker(storage, conv.meta.id)
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    # Cleared by an Unlock elsewhere: republished.
    marker.unlink()
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert marker.read_text().startswith("%d@" % os.getpid())
    proc = _spawn_live_process()
    try:
      # Taken by another live process: held, untouched, and the lease is
      # still this owner's -- its writes are refused until the marker is back.
      marker.write_text("%d\n" % proc.pid, encoding="utf-8")
      assert storage.defend_lease(lease) == LOCK_HELD
      assert marker.read_text() == "%d\n" % proc.pid
      assert not lease.revoked
      conv.append(_text("assistant", "two"))
      assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
    finally:
      proc.kill()
      proc.wait()
    # The other holder is gone: its marker is stale, and the next poll heals.
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert marker.read_text().startswith("%d@" % os.getpid())
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
    # A fault reading our own marker is inconclusive: never a demotion.
    with _patched(storage_module, "_marker_state",
                  lambda p: storage_module._MARKER_UNREADABLE):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
    # A lease that was given back defends nothing and publishes nothing.
    storage.release_lease(lease)
    assert storage.defend_lease(lease) == LOCK_HELD
    assert not marker.exists()
    assert storage.defend_lease(None) == LOCK_HELD


def exercise_a_lease_without_a_marker_gains_one_when_defended():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")

    def no_space(self, p):
      return OSError(errno.ENOSPC, "no space")

    with _patched(ConversationStorage, "_publish_marker", no_space):
      status, lease = storage.acquire_lease(conv.meta.id)
      assert status == LOCK_UNAVAILABLE and not lease.has_marker
      assert storage.defend_lease(lease) == LOCK_UNAVAILABLE
      assert not lease.has_marker
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.has_marker and _marker(storage, conv.meta.id).exists()


def exercise_a_lease_without_a_marker_gains_one_at_its_next_save():
  """A headless run never polls, so it is a save that puts a missing marker
  there: after one that could not be written when the lease was taken, and
  after an Unlock, also if the one that took the conversation has crashed.
  Nobody else gets the conversation from then on."""
  for lost in ("never had one", "unlocked", "unlocked, then a crash"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      if lost == "never had one":
        lease = _without_a_marker(storage, cid)
      else:
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
        if lost.endswith("crash"):
          with held_by_another_process(storage, cid):
            pass                        # its marker stays
      turn = _turn(storage, lease, conv)
      conv.append(_text("assistant", "two"))
      assert turn.save_snapshot() is True, lost
      assert lease.has_marker and storage.own_lock_intact(cid), lost
      assert _acquire_in_another_process(tmp, cid) == \
        "STATUS=%s LEASE=False" % LOCK_HELD, lost
      assert ConversationStorage(tmp, log=null_out()).acquire_lease(cid) == (
        LOCK_HELD, None), lost
      conv.append(_text("user", "three"))
      assert _settled(turn) == COMMITTED, (lost, turn.settle_error)
      assert _texts(storage.load(cid)) == ["one", "two", "three"], lost
      # The marker is this lease's: a release removes it.
      storage.release_lease(lease)
      assert not _marker(storage, cid).exists(), lost
  # The first save of all is such a save. Its marker is there when it returns,
  # so there is nothing left to warn of.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    real_publish = ConversationStorage._publish_marker
    tries = []

    def first_fails(self, p):
      tries.append(p)
      if len(tries) == 1:
        return OSError(errno.ENOSPC, "injected")
      return real_publish(self, p)

    with _patched(ConversationStorage, "_publish_marker", first_fails):
      status, lease = storage.first_save(conv)
    assert lease.has_marker and storage.own_lock_intact(conv.meta.id)
    assert status == LOCK_ACQUIRED, status
    assert _texts(storage.load(conv.meta.id)) == ["one"]


def exercise_a_directory_that_can_be_written_again_is_saved_to():
  """The lease was taken while the directory could not be written, so nothing
  was saved. A permission that comes back is found by the next save, which
  publishes the marker, and nothing the user said since is lost."""
  for found_by in ("an autosave", "the commit", "a save of the driver",
                   "a poll", "a question"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      with _denied():
        status, lease = storage.first_save(conv)
        assert status == LOCK_ACQUIRED and lease.unwritable, status
        turn = _turn(storage, lease, conv)
        assert turn.save_snapshot() is False
        assert storage.can_write(lease) is False
        assert lease.unwritable and not lease.has_marker
        assert not (storage.conv_dir(cid) / "messages.json").exists()
      conv.append(_text("assistant", "two"))
      if found_by == "an autosave":
        assert turn.save_snapshot() is True
        assert _texts(storage.load(cid)) == ["one", "two"]
      elif found_by == "the commit":
        assert _settled(turn) == COMMITTED, turn.settle_error
      elif found_by == "a save of the driver":
        assert storage.save(conv, lease=lease) is True
      elif found_by == "a poll":
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
      else:
        assert storage.can_write(lease) is True
      assert lease.has_marker and not lease.unwritable, found_by
      assert storage.own_lock_intact(cid), found_by
      assert _acquire_in_another_process(tmp, cid) == \
        "STATUS=%s LEASE=False" % LOCK_HELD, found_by
      if turn.settle_result is None:
        assert _settled(turn) == COMMITTED, (found_by, turn.settle_error)
      assert _texts(storage.load(cid)) == ["one", "two"], found_by
      assert [m.id for m in storage.list_conversations()] == [cid], found_by


def exercise_a_project_that_gets_its_permission_back_is_saved_to():
  """The same with a directory whose permission is really taken away."""
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_a_project_that_gets_its_permission_back_is_saved_"
          "to: needs POSIX permissions and a user other than root")
    return
  for denied in ("the project", "the conversation"):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id
      if denied == "the conversation":
        save_and_release(storage, conv)
      d = tmp if denied == "the project" else storage.conv_dir(cid)
      conv.append(_text("assistant", "two"))
      os.chmod(d, 0o500)
      try:
        status, lease = storage.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and lease.unwritable, denied
        turn = _turn(storage, lease, conv)
        assert turn.save_snapshot() is False
        assert _settled(turn) == NOT_APPLICABLE and turn.settle_error == ""
        assert lease.unwritable and not lease.has_marker
        assert len(log.getvalue().splitlines()) == 1, log.getvalue()
      finally:
        os.chmod(d, 0o700)
      turn = _turn(storage, lease, conv)
      assert _settled(turn) == COMMITTED, (denied, turn.settle_error)
      assert lease.has_marker and not lease.unwritable
      assert _texts(storage.load(cid)) == ["one", "two"], denied


def exercise_a_directory_that_stays_unwritable_is_tried_quietly():
  """Every save tries again in a directory that cannot be written, and the log
  has one line for all of it. Nothing is saved, and no failure is reported."""
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    cid = conv.meta.id
    tries = []

    def failing(code):
      def publish(self, p):
        tries.append(p)
        # As the system words it: with the name of the file, which is another
        # one at each attempt.
        return OSError(code, "injected", "%s.%d" % (p, len(tries)))
      return _patched(ConversationStorage, "_publish_marker", publish)

    def said():
      return [line for line in log.getvalue().splitlines() if cid in line]

    with _denied(), failing(errno.EACCES):
      _status, lease = storage.acquire_lease(cid)
      assert lease.unwritable and len(tries) == 1 and len(said()) == 1, said()
      turn = _turn(storage, lease, conv)
      for _ in range(3):
        assert turn.save_snapshot() is False
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert _settled(turn) == NOT_APPLICABLE and turn.settle_error == ""
      assert len(tries) == 6, "it was not tried again"
      assert len(said()) == 1, said()
      assert lease.unwritable and not lease.has_marker
      # Another reason is news, and so is the first one after it.
      for code in (errno.EROFS, errno.EACCES):
        with failing(code):
          for _ in range(2):
            assert storage.can_write(lease) is False
        assert len(said()) == {errno.EROFS: 2, errno.EACCES: 3}[code], said()
      # And so is the same one, for the next owner.
      storage.release_lease(lease)
      _status, lease = storage.acquire_lease(cid)
      assert lease.unwritable and len(said()) == 4, said()
    assert not (storage.conv_dir(cid) / "messages.json").exists()
    # Nor does a poll say on each tick that the disk is full.
    storage.release_lease(lease)
    before = len(said())
    with failing(errno.ENOSPC):
      _status, lease = storage.acquire_lease(cid)
      for _ in range(3):
        assert storage.defend_lease(lease) == LOCK_UNAVAILABLE
      assert len(said()) == before + 1, said()
    # A marker that was there in between makes the same failure news again.
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    storage.clear_conversation_lock(cid)
    with failing(errno.ENOSPC):
      assert storage.defend_lease(lease) == LOCK_UNAVAILABLE
    assert len(said()) == before + 2, said()


def exercise_a_retry_does_not_write_over_another_process():
  """The directory can be written again, and another process was there first.
  The owner's save goes through the checks of any other: it is refused while
  the other one holds the conversation, and after it has saved."""
  for lost in ("unwritable", "never had one"):
    for theirs in ("holds it", "saved it and left", "saved it and holds it"):
      where = (lost, theirs)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid, lost == "unwritable")
        turn = _turn(storage, lease, conv)
        conv.append(_text("assistant", "mine"))
        if "saved" in theirs:
          save_in_another_process(tmp, cid, text="THEIRS")
        with contextlib.ExitStack() as during:
          if "holds" in theirs:
            marker = during.enter_context(held_by_another_process(storage, cid))
            held = marker.read_text()
          assert turn.save_snapshot() is False, where
          assert not lease.unwritable, "the directory can be written"
          assert _settled(turn) == FAILED, where
          words = ("another phenix.agent saved" if "saved" in theirs
                   else "open in another phenix.agent")
          assert words in turn.settle_error, (where, turn.settle_error)
          if "holds" in theirs:
            assert marker.read_text() == held and not lease.has_marker, where
          else:
            assert not _marker(storage, cid).exists(), where
        assert _texts(storage.load(cid)) == (
          ["one", "THEIRS"] if "saved" in theirs else ["one"]), where


def exercise_a_lease_that_is_behind_gets_no_marker():
  """The user unlocks a conversation that a run holds, opens it, says something
  and leaves. The run can save nothing from then on, so it must not take the
  conversation back: the user, who has the newer one, would be locked out for
  as long as the run lasts."""
  real_publish = ConversationStorage._publish_marker
  for lost in ("unlocked", "never had one", "unwritable"):
    for by in ("an autosave", "a poll", "a question"):
      where = (lost, by)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        if lost == "unlocked":
          _status, lease = storage.first_save(conv)
          storage.clear_conversation_lock(cid)
        else:
          save_and_release(storage, conv)
          lease = _without_a_marker(storage, cid, lost == "unwritable")
        save_in_another_process(tmp, cid, text="THEIRS")
        turn = _turn(storage, lease, conv)
        conv.append(_text("assistant", "mine"))
        for others in ("none so far", "one that left", "one that died"):
          if by == "an autosave":
            assert turn.save_snapshot() is False, where
          elif by == "a poll":
            # A poll comes often. It writes nothing to find this out, no
            # marker that it would take back again either. If the lease says
            # that nothing can be written, it tries that with another file.
            tried = []

            def publish(self, p):
              tried.append(p)
              return real_publish(self, p)

            with _patched(ConversationStorage, "_publish_marker", publish), \
                 contextlib.nullcontext() if lease.unwritable else _patched(
                   storage_module, "_write_tmp", None):
              assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
            assert tried == [], ("the poll tried to publish", where)
            assert lease.behind is True, where
          else:
            assert storage.can_write(lease) is True, where
          assert not lease.unwritable, where
          assert not storage.own_lock_intact(cid), (
            "the run took the conversation back", where, others)
          assert list(tmp.rglob("*.tmp")) == [], where
          if others == "none so far":
            # The next owner gives the conversation back again.
            save_in_another_process(tmp, cid, text="THEIRS")
          elif others == "one that left":
            assert _acquire_in_another_process(tmp, cid) == \
              "STATUS=%s LEASE=True" % LOCK_ACQUIRED, where
        assert _settled(turn) == FAILED, (where, turn.settle_result)
        assert "another phenix.agent saved" in turn.settle_error, (
          where, turn.settle_error)
        assert not storage.own_lock_intact(cid), where
        # A window loads it, and has it again.
        loaded = storage.load(cid)
        assert _texts(loaded) == ["one", "THEIRS", "THEIRS"], where
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert storage.own_lock_intact(cid) and lease.has_marker, where
        assert storage.save_snapshot(loaded, lease=lease) == SAVE_WRITTEN


def exercise_no_marker_is_published_while_the_files_cannot_be_read():
  """Whether the lease is behind cannot be told then. The next attempt looks
  again, and the marker is back with it if nobody else has saved."""
  both = ("messages.json", "meta.json")
  for lost in ("unlocked", "never had one", "unwritable"):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id
      if lost == "unlocked":
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
      else:
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid, lost == "unwritable")
      conv.append(_text("assistant", "two"))
      with _unreadable(*both):
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, lost
        assert not _marker(storage, cid).exists(), lost
        assert _settled(_turn(storage, lease, conv)) == FAILED, lost
        assert "files cannot be read" in log.getvalue(), log.getvalue()
        assert not _marker(storage, cid).exists(), lost
      assert _settled(_turn(storage, lease, conv)) == COMMITTED, lost
      assert storage.own_lock_intact(cid) and lease.has_marker, lost


def exercise_an_unwritable_directory_that_another_host_holds():
  """A project is mounted read-only here and open on another host. There is
  still nothing to save here, and nothing to report, also once that host has
  saved the conversation."""
  for saved in (False, True):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      lease = _without_a_marker(storage, cid, permanent=True)
      if saved:
        save_in_another_process(tmp, cid, text="THEIRS")
      conv.append(_text("assistant", "mine"))
      with held_by_another_process(storage, cid):
        before = len(log.getvalue().splitlines())
        with _denied():
          for _ in range(2):
            assert storage.can_write(lease) is False and lease.unwritable
            assert storage.defend_lease(lease) == LOCK_HELD
            turn = _turn(storage, lease, conv)
            assert turn.save_snapshot() is False
            assert _settled(turn) == NOT_APPLICABLE and turn.settle_error == ""
        assert len(log.getvalue().splitlines()) == before, log.getvalue()
        # In a directory of ours the holder is the reason.
        assert storage.can_write(lease) is True and not lease.has_marker
        assert not lease.unwritable
      assert _texts(storage.load(cid)) == (
        ["one", "THEIRS"] if saved else ["one"])


def exercise_a_passing_fault_does_not_show_that_a_directory_can_be_written():
  """One moment in which a network mount answers nothing says neither that a
  directory can be written nor that it cannot. It stays the one that this
  lease saves nothing in, without a word, until something is written there."""
  unreadable = _patched(storage_module, "_marker_state",
                        lambda p: storage_module._MARKER_UNREADABLE)

  def no_answer(*args, **kwargs):
    raise OSError(errno.EIO, "injected")

  for state in ("unreadable marker", "held", "behind"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      lease = _without_a_marker(storage, cid, permanent=True)
      if state == "behind":
        save_in_another_process(tmp, cid, text="THEIRS")
      with contextlib.ExitStack() as during:
        if state == "unreadable marker":
          during.enter_context(unreadable)
        elif state == "held":
          during.enter_context(held_by_another_process(storage, cid))
        during.enter_context(_no_marker(errno.EIO))
        during.enter_context(_patched(storage_module, "_write_tmp", no_answer))
        try:
          assert _turn(storage, lease, conv).save_snapshot() is False
        except OSError as e:
          assert e.errno == errno.EIO, e
        assert lease.unwritable, state
      with _denied():
        for _ in range(2):
          turn = _turn(storage, lease, conv)
          assert _settled(turn) == NOT_APPLICABLE, (state, turn.settle_error)
      assert storage.can_write(lease) is True and not lease.unwritable, state


def exercise_a_lease_that_could_save_goes_on_saying_that_it_cannot():
  """Only a lease taken where nothing can be written saves nothing without a
  word. One that came without a marker for a passing reason has saved. If the
  permission goes later, each turn reports that it was not saved."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    lease = _without_a_marker(storage, cid)
    with _no_marker():
      assert _settled(_turn(storage, lease, conv)) == COMMITTED
    with _denied():
      for _ in range(2):
        turn = _turn(storage, lease, conv)
        assert _settled(turn) == FAILED, turn.settle_result
        assert "injected" in turn.settle_error, turn.settle_error
        assert not lease.unwritable
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert not lease.unwritable and not lease.has_marker
  # A lease that was unwritable, and whose directory now fails for another
  # reason: the save is tried, and says what is wrong.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    lease = _without_a_marker(storage, conv.meta.id, permanent=True)

    def full(tmp_path, path):
      raise OSError(errno.ENOSPC, "no space left")

    with _no_marker(), _patched(storage_module, "_atomic_replace", full):
      turn = _turn(storage, lease, conv)
      assert _settled(turn) == FAILED, turn.settle_result
      assert "no space left" in turn.settle_error, turn.settle_error
    # That does not show that it can be written.
    with _denied():
      assert _settled(_turn(storage, lease, conv)) == NOT_APPLICABLE
    # A save that was written does, also with no marker to be had. From now
    # on one that cannot be made is reported.
    with _no_marker():
      assert _settled(_turn(storage, lease, conv)) == COMMITTED
      assert not lease.unwritable and not lease.has_marker
    with _denied():
      assert _settled(_turn(storage, lease, conv)) == FAILED
    assert _settled(_turn(storage, lease, conv)) == COMMITTED
    assert lease.has_marker


def exercise_whether_a_lease_can_be_written_now():
  """What a turn asks before it leaves a save out, and a window before it
  leaves a conversation. Only a lease that says ``unwritable`` costs a look at
  the disk, and one that was given back publishes nothing."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)

    def touched(self, conv_id):
      raise AssertionError("the marker was tried")

    with _patched(ConversationStorage, "_take_marker", touched):
      assert storage.can_write(lease) is True
      storage.release_lease(lease)
      assert storage.can_write(lease) is False
      assert storage.can_write(None) is False
    lease = _without_a_marker(storage, cid, permanent=True)
    storage.release_lease(lease)
    with _patched(ConversationStorage, "_take_marker", touched):
      assert storage.can_write(lease) is False
      turn = _turn(storage, lease, conv)
      assert _settled(turn) == NOT_APPLICABLE
    assert not _marker(storage, cid).exists()


def exercise_a_directory_that_a_save_opens_again_can_be_written():
  """The directory that holds the conversations has lost its owner's write
  permission, and a new conversation has none of its own yet. A save gives that
  back before it writes, so whoever asks whether one can be made is told that it
  can. Where it cannot be given back, nothing is saved, and nobody is told a
  failure."""
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_a_directory_that_a_save_opens_again_can_be_"
          "written: needs POSIX permissions and a user other than root")
    return
  for asked_by in ("a turn", "a question", "a poll"):
    with _project() as (tmp, storage, _log):
      save_and_release(storage, _conv("another one"))
      conv = _conv("one")
      cid = conv.meta.id
      root = storage.conv_dir(cid).parent
      os.chmod(root, 0o500)
      _status, lease = storage.first_save(conv)
      assert lease.unwritable and not storage.conv_dir(cid).exists(), asked_by
      # As on a mount that is read-only, or whose ticket has expired.
      with _patched(storage_module, "_restrict", lambda path, mode: None):
        assert storage.can_write(lease) is False, asked_by
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, asked_by
        assert _settled(_turn(storage, lease, conv)) == NOT_APPLICABLE, asked_by
      assert lease.unwritable and not storage.conv_dir(cid).exists(), asked_by
      if asked_by == "a turn":
        turn = _turn(storage, lease, conv)
        assert _settled(turn) == COMMITTED, (
          "a turn was left out that a save would have saved",
          turn.settle_result)
        assert _texts(storage.load(cid)) == ["one"]
      elif asked_by == "a question":
        assert storage.can_write(lease) is True
      else:
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert not lease.unwritable and storage.own_lock_intact(cid), asked_by
      assert root.stat().st_mode & 0o777 == 0o700, asked_by


def exercise_a_look_leaves_the_modes_of_the_directories_alone():
  """Who may read a project, and that nobody may write in it, is the owner's
  to say. A save makes its directories private. A poll, or the question whether
  anything can be saved, does so only where the conversation has no directory
  yet and one could be made."""
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_a_look_leaves_the_modes_of_the_directories_alone: "
          "needs POSIX permissions and a user other than root")
    return
  for state in ("unlocked", "deleted", "archived"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      own = storage.conv_dir(cid)
      above = [storage.root, own.parent]
      closed = [own] + above[::-1]
      if state == "archived":           # chmod -R a-w,g+rX
        storage.release_lease(lease)
        for d in closed:
          os.chmod(d, 0o550)
        _status, lease = storage.acquire_lease(cid)
        assert lease.unwritable
        conv = storage.load(cid)
      else:
        storage.clear_conversation_lock(cid)
        if state == "deleted":
          _deleted_by_another_process(storage, cid)
        for d in above:                 # the group may read it from now on
          os.chmod(d, 0o750)
      before = [d.stat().st_mode & 0o777 for d in above]
      try:
        for look in ("a poll", "a poll", "a question", "a turn", "a poll"):
          if look == "a poll":
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, state
          elif look == "a question":
            assert storage.can_write(lease) is (state != "archived"), state
          elif state == "archived":     # the other two would be saved
            assert _settled(_turn(storage, lease, conv)) == NOT_APPLICABLE
          assert [d.stat().st_mode & 0o777 for d in above] == before, (
            "only looking changed who may read or write", state, look)
        assert lease.unwritable is (state == "archived"), state
        assert storage.own_lock_intact(cid) is (state == "unlocked"), state
      finally:
        for d in above + [own] * own.exists():
          os.chmod(d, 0o700)


class _OnlyTheMarkerIsDenied:
  """``os`` for a directory in which everything can be written but a file of
  the name ``.open``: no hard links there, and the name itself is denied. On
  Windows it is for as long as somebody still reads a marker that was
  deleted."""

  def __getattr__(self, name):
    return getattr(os, name)

  def link(self, *args):
    raise PermissionError(errno.EACCES, "no links")

  def open(self, path, *args):
    raise PermissionError(errno.EACCES, "delete pending", path)


def exercise_a_directory_where_only_the_marker_is_denied_is_saved_to():
  """The attempt at the marker writes its temporary file, and the marker is
  denied. The directory can be written, so the turns are saved, and the owner is
  told that nobody is kept out."""
  for taken in ("just then", "while nothing could be written"):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id

      def said():
        return [line for line in log.getvalue().splitlines()
                if "could not publish" in line]

      if taken != "just then":
        with _denied():
          _status, lease = storage.first_save(conv)
          assert lease.unwritable
      with _patched(storage_module, "os", _OnlyTheMarkerIsDenied()):
        if taken == "just then":
          status, lease = storage.first_save(conv)
          assert status == LOCK_UNAVAILABLE, status
          assert not lease.unwritable
          assert _texts(storage.load(cid)) == ["one"]
        assert storage.can_write(lease) is True, taken
        for i in range(3):
          conv.append(_text("assistant", "turn %d" % i))
          turn = _turn(storage, lease, conv)
          assert _settled(turn) == COMMITTED, (
            taken, turn.settle_result, turn.settle_error)
          assert storage.defend_lease(lease) == LOCK_UNAVAILABLE, taken
        assert not lease.unwritable and not lease.has_marker, taken
        # Each look at it failed. That is news once for each owner.
        assert len(said()) == 1, said()
        # A marker that cannot be read can be another process's.
        with _patched(storage_module, "_marker_state",
                      lambda p: storage_module._MARKER_UNREADABLE):
          turn = _turn(storage, lease, conv)
          assert _settled(turn) == FAILED, (taken, turn.settle_result)
          assert "lock file" in turn.settle_error, turn.settle_error
        # And one that another process has keeps us out.
        other = _conv("two")
        save_and_release(storage, other)
        with held_by_another_process(storage, other.meta.id):
          assert storage.acquire_lease(other.meta.id) == (LOCK_HELD, None)
      assert _texts(storage.load(cid))[-1] == "turn 2", taken
      assert list(tmp.rglob("*.tmp")) == [], taken
      # The name is free again.
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, taken
      assert lease.has_marker and storage.own_lock_intact(cid), taken


def exercise_a_look_at_the_marker_does_not_bring_a_directory_back():
  """A conversation that has no marker can be deleted by another process while
  it is open here. A poll, and the question whether anything can be saved, leave
  it deleted. A save makes what it needs, and has the marker there before the
  files."""
  for lost in ("behind", "unlocked", "never had one", "unwritable"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      if lost in ("behind", "unlocked"):
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
      else:
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid, lost == "unwritable")
      if lost == "behind":
        _write_as_another_process(storage, cid, 5, 5, text="THEIRS")
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert lease.behind is True
      _deleted_by_another_process(storage, cid)
      before = sorted(str(p) for p in tmp.rglob("*"))

      def looks(can):
        for _ in range(2):
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, lost
          assert storage.can_write(lease) is can, lost
          assert not storage.conv_dir(cid).exists(), (
            "a look at the marker made the directory again", lost)
        assert sorted(str(p) for p in tmp.rglob("*")) == before, lost

      if lost == "unwritable":
        # Nothing can be written: nothing is, and that is no failure.
        with _denied():
          looks(False)
          assert _settled(_turn(storage, lease, conv)) == NOT_APPLICABLE
          assert lease.unwritable and not storage.conv_dir(cid).exists()
      looks(True)
      assert lease.unwritable is False, lost
      had_marker = []
      real_replace = storage_module._atomic_replace

      def replace(tmp_path, path):
        had_marker.append(storage.own_lock_intact(cid))
        return real_replace(tmp_path, path)

      with _patched(storage_module, "_atomic_replace", replace):
        assert storage.save(conv, reindex=False, lease=lease) is True, lost
      if lost != "behind":              # that save found out that it is not
        assert had_marker == [True, True], (lost, had_marker)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, lost
      assert storage.own_lock_intact(cid) and not lease.behind, lost
      assert _texts(storage.load(cid)) == ["one"], lost


def exercise_a_directory_that_cannot_be_looked_at_is_not_a_deleted_one():
  """A poll is to put the marker back, and the network does not answer when it
  asks whether the directory is there. That is no sign that the conversation was
  deleted, so the marker is written, and where that fails as well, the holder
  is told."""

  class NoAnswer:

    def __getattr__(self, name):
      return getattr(os, name)

    def stat(self, *args, **kwargs):
      raise OSError(errno.EIO, "injected")

  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    with _patched(storage_module, "os", NoAnswer()):
      with _no_marker(errno.EIO):
        assert storage.defend_lease(lease) == LOCK_UNAVAILABLE, \
          "nobody is kept out, and the holder is not told"
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert storage.own_lock_intact(cid), "taken for a deleted conversation"


def exercise_a_poll_makes_the_directory_that_a_lease_never_had():
  """A new conversation has no directory yet if it could not be made when the
  lease was taken. Nobody has deleted that one, so the poll that can make it
  does, with the marker in it: a window saves what it has once that is there."""
  for code in (errno.EACCES, errno.ENOSPC):
    with _project() as (tmp, storage, _log):
      cid = _conv("one").meta.id

      def denied(*args, **kwargs):
        raise OSError(code, "injected")

      with _patched(Path, "mkdir", denied):
        status, lease = storage.acquire_lease(cid)
        assert lease.unwritable is (code == errno.EACCES), status
        assert storage.defend_lease(lease) == (
          LOCK_ACQUIRED if lease.unwritable else LOCK_UNAVAILABLE), code
      assert not (tmp / ".phenix_agent").exists(), code
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, code
      assert storage.own_lock_intact(cid) and lease.has_marker, code
      assert not lease.unwritable, code


@contextlib.contextmanager
def _held_attempt(storage, lease, paused_at, attempt):
  """Run ``attempt`` on a thread named ``attempt`` until it is at the marker
  of ``lease``, about to write it or with it written. Yields ``resume()``,
  which lets it go on and returns what it returned."""
  inside = threading.Event()
  go_on = threading.Event()
  real_take = ConversationStorage._take_marker

  def held_take(self, conv_id):
    if threading.current_thread().name != "attempt":
      return real_take(self, conv_id)
    taken = None
    if paused_at == "after the marker":
      taken = real_take(self, conv_id)
    inside.set()
    assert go_on.wait(60)
    return taken if taken is not None else real_take(self, conv_id)

  results = []
  thread = threading.Thread(
    name="attempt", daemon=True, target=lambda: results.append(attempt()))

  def resume():
    go_on.set()
    thread.join(10)
    assert not thread.is_alive()
    return results[0]

  with _patched(ConversationStorage, "_take_marker", held_take):
    thread.start()
    try:
      assert inside.wait(10), "no attempt at the marker was made"
      assert _marker(storage, lease.conv_id).exists() == (
        paused_at == "after the marker")
      yield resume
    finally:
      go_on.set()
      thread.join(10)


def exercise_a_release_during_an_attempt_at_the_marker_leaves_none():
  """A save, or a poll, is publishing the marker of its lease when the lease
  is given back. The release does not wait for it, and the marker does not
  stay behind: it would keep every other process out for as long as this one
  lives. Until it is gone nobody else is let in."""
  for by in ("a save", "a poll", "a question"):
    for paused_at in ("before the marker", "after the marker"):
      where = (by, paused_at)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid, permanent=(by == "a question"))
        other = ConversationStorage(tmp, log=null_out())
        attempt, told = {
          "a save": (lambda: storage.save_snapshot(
            conv, reindex=False, lease=lease), SAVE_REFUSED),
          "a poll": (lambda: storage.defend_lease(lease), LOCK_HELD),
          "a question": (lambda: storage.can_write(lease), False)}[by]
        with _held_attempt(storage, lease, paused_at, attempt) as resume:
          storage.release_lease(lease)
          assert lease.revoked, where
          assert other.acquire_lease(cid) == (LOCK_HELD, None), (
            "let in while the marker of the former owner is written", where)
          assert resume() == told, where
        assert not lease.has_marker, where
        assert not _marker(storage, cid).exists(), (
          "a marker with no owner was left", where)
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=True" % LOCK_ACQUIRED, where
        status, second = other.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and second.has_marker, where


def exercise_a_release_just_before_an_attempt_at_the_marker_prevents_it():
  """A poll finds no marker on disk, and the lease is given back before it
  goes to publish one."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    real_state = storage_module._marker_state

    def state_then_release(path):
      state = real_state(path)
      if not lease.revoked:
        storage.release_lease(lease)
      return state

    with _patched(storage_module, "_marker_state", state_then_release):
      assert storage.defend_lease(lease) == LOCK_HELD
    assert lease.revoked and not _marker(storage, cid).exists(), \
      "a marker with no owner was left"
    assert storage.acquire_lease(cid)[0] == LOCK_ACQUIRED


def exercise_a_marker_of_ours_that_was_left_behind_gets_its_owner():
  """A release could not remove our marker, and the next lease is taken while
  the directory cannot be written. The marker on disk is ours, which does not
  show that anything can be saved. Once it can, the marker belongs to that
  lease, which removes it at the end."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, first = storage.first_save(conv)
    with _denied():
      with _patched(ConversationStorage, "_drop_marker",
                    lambda self, entry, conv_id: setattr(entry, "claim", None)):
        storage.release_lease(first)
      assert storage.own_lock_intact(cid), "the marker was to stay behind"
      _status, lease = storage.acquire_lease(cid)
      assert lease.unwritable and not lease.has_marker
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert storage.can_write(lease) is False and lease.unwritable
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.has_marker and not lease.unwritable
    storage.release_lease(lease)
    assert not _marker(storage, cid).exists()


def exercise_a_release_waits_for_the_last_of_two_to_remove_the_marker():
  """A save is inside its replace and a poll is at the marker when the lease
  is given back. Whichever of them ends last removes the marker."""
  for last in ("the save", "the poll"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      lease = _without_a_marker(storage, cid)
      other = ConversationStorage(tmp, log=null_out())
      inside = threading.Event()
      go_on = threading.Event()
      real_replace = storage_module._atomic_replace
      real_publish = ConversationStorage._publish_marker

      def held_replace(tmp_path, path):
        if threading.current_thread().name == "save" and not inside.is_set():
          inside.set()
          assert go_on.wait(60)
        return real_replace(tmp_path, path)

      def publish(self, p):
        if threading.current_thread().name == "save":
          return OSError(errno.ENOSPC, "injected")
        return real_publish(self, p)

      results = []
      save = threading.Thread(
        name="save", daemon=True, target=lambda: results.append(
          storage.save_snapshot(conv, reindex=False, lease=lease)))

      def let_the_save_end():
        go_on.set()
        save.join(10)
        assert results == [SAVE_WRITTEN], results

      with _patched(storage_module, "_atomic_replace", held_replace), \
           _patched(ConversationStorage, "_publish_marker", publish):
        save.start()
        try:
          assert inside.wait(10)
          with _held_attempt(storage, lease, "after the marker",
                             lambda: storage.defend_lease(lease)) as resume:
            storage.release_lease(lease)
            (let_the_save_end if last == "the poll" else resume)()
            assert _marker(storage, cid).exists(), last
            assert other.acquire_lease(cid) == (LOCK_HELD, None), last
            (resume if last == "the poll" else let_the_save_end)()
        finally:
          go_on.set()
          save.join(10)
      assert not _marker(storage, cid).exists(), last
      assert other.acquire_lease(cid)[0] == LOCK_ACQUIRED, last


def exercise_a_release_with_no_marker_waits_for_the_save_in_its_replace():
  """No marker could be written, and the lease is given back while a save under
  it is inside its replace. The next owner in this process is let in when that
  save is over. Before, it would load what the save is about to replace, and
  save that over it."""
  for ends in ("is written", "raises, and is on disk", "raises"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      lease = _without_a_marker(storage, cid)
      other = ConversationStorage(tmp, log=null_out())
      conv.append(_text("assistant", "two"))
      with _no_marker(), \
           _stalled_save(storage, conv, lease, ends=ends) as resume:
        storage.release_lease(lease)
        assert lease.revoked and not _marker(storage, cid).exists(), ends
        for asked in (storage, other):
          assert asked.acquire_lease(cid) == (LOCK_HELD, None), (
            ends, "let in while the former owner's save is in its replace")
        assert resume() == (
          SAVE_WRITTEN if ends == "is written" else "raised"), ends
      status, second = other.acquire_lease(cid)
      assert status == LOCK_ACQUIRED and second.has_marker, (ends, status)
      loaded = other.load(cid)
      assert _texts(loaded) == (
        ["one"] if ends == "raises" else ["one", "two"]), ends
      loaded.append(_text("user", "three"))
      assert other.save(loaded, lease=second) is True, ends
      assert _texts(storage.load(cid)) == _texts(loaded), ends


def _without_a_marker(storage, conv_id, permanent=False):
  """A lease whose marker could not be written: for a passing reason, or in a
  directory that is taken for one that cannot be written."""
  with _no_marker(errno.EACCES if permanent else errno.ENOSPC):
    status, lease = storage.acquire_lease(conv_id)
  assert lease is not None and not lease.has_marker, status
  assert lease.unwritable is permanent
  return lease


def exercise_a_conversation_saved_elsewhere_is_loaded_before_it_is_saved():
  """A holder can lose a conversation, to an Unlock or because it never had a
  marker, and get it back once the other process has saved and gone. What it
  has in memory is older than what is on disk by then. It writes nothing
  until it has loaded the conversation again."""
  # How the first owner lost the marker, and how it comes to save again: after
  # a poll, or before one (a headless run has none).
  for lost in ("unlocked", "unlocked, and the other one crashed",
               "never had one", "unwritable", "released"):
    for polls in (True, False):
      where = (lost, polls)
      with _project() as (tmp, storage, log):
        conv = _conv("one")
        cid = conv.meta.id
        if lost.startswith("unlocked") or lost == "released":
          _status, lease = storage.first_save(conv)
        else:
          save_and_release(storage, conv)
          lease = _without_a_marker(storage, cid, lost == "unwritable")
          with _no_marker():
            assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
        if lost.startswith("unlocked"):
          storage.clear_conversation_lock(cid)
        elif lost == "released":
          storage.release_lease(lease)
        save_in_another_process(tmp, cid, text="THEIRS")
        if lost.endswith("crashed"):    # its marker is still there
          with held_by_another_process(storage, cid):
            pass
        if lost == "released":
          _status, lease = storage.acquire_lease(cid)
        elif polls:
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          # A driver can tell before it lets the user go on.
          assert lease.behind is True, where
        conv.append(_text("assistant", "mine"))
        assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED, \
          ("an older transcript went over a newer one", where)
        assert storage.save(conv, lease=lease) is False, where
        assert _texts(storage.load(cid)) == ["one", "THEIRS"], where
        assert "loaded again" in log.getvalue(), log.getvalue()
        assert not lease.revoked
        assert storage.own_lock_intact(cid) == (lost == "released"), where

        # The load just made is this process's. The lease is good again.
        assert lease.behind is False, where
        loaded = storage.load(cid)
        loaded.append(_text("assistant", "two"))
        assert storage.save_snapshot(loaded, lease=lease) == SAVE_WRITTEN
        assert _texts(storage.load(cid)) == ["one", "THEIRS", "two"], where


def exercise_a_lease_says_that_it_is_behind():
  """``lease.behind`` is what a driver looks at before it lets the user go
  on: true as soon as storage has given the conversation (back), false after
  a load of it, whichever storage object made that."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    other_conv = _conv("x")
    storage.first_save(other_conv)
    assert lease.behind is False
    storage.clear_conversation_lock(cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    assert lease.behind is False, "not looked at yet"
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True and lease.has_marker
    # Asking again changes nothing, nor does a load of something else.
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    storage.load(other_conv.meta.id)
    storage.list_conversations()
    assert lease.behind is True
    ConversationStorage(tmp, log=null_out()).load(cid)
    assert lease.behind is False
    # A save of ours that replaced nothing used up a number. The other process
    # writes the same one.
    def failing(tmp_path, path):
      raise OSError("injected")

    with _patched(storage_module, "_atomic_replace", failing):
      try:
        storage.save(conv, lease=lease)
      except OSError as e:
        assert "injected" in str(e), e
      else:
        raise AssertionError("the save did not fail")
    storage.clear_conversation_lock(cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True
    storage.load(cid)
    # Saved elsewhere once more, and only half: the messages are newer, the
    # metadata file is not.
    storage.clear_conversation_lock(cid)
    path = storage.conv_dir(cid) / "messages.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["snapshot"] += 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True
    storage.load(cid)
    assert lease.behind is False


def exercise_a_poll_that_cannot_write_the_marker_still_says_it_is_behind():
  """The marker still cannot be written when the other process has gone. The
  lease says that the conversation was saved. That comes first: it gets no
  marker until it was loaded, so there is no failure of one to report."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    save_and_release(storage, conv)
    lease = _without_a_marker(storage, cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    with _no_marker():
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is True and not lease.has_marker
      storage.load(cid)
      assert storage.defend_lease(lease) == LOCK_UNAVAILABLE


def exercise_a_load_begun_before_the_lease_does_not_clear_it():
  """A load that read its files before another process saved returns the
  older transcript, whenever it returns."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    save_and_release(storage, conv)
    leases = []
    real_read = storage_module._read_json

    def read(path, *args, **kwargs):
      doc = real_read(path, *args, **kwargs)
      if not leases:
        leases.append(None)
        save_in_another_process(tmp, cid, text="THEIRS")
        leases[0] = storage.acquire_lease(cid)[1]
        assert leases[0].behind is True
      return doc

    with _patched(storage_module, "_read_json", read):
      loaded = storage.load(cid)
    assert _texts(loaded) == ["one"]
    (lease,) = leases
    assert lease.behind is True, "the older transcript would be saved"
    assert storage.save(loaded, lease=lease) is False
    storage.load(cid)
    assert lease.behind is False


def _numbers(storage, cid):
  """The snapshot numbers on disk, of the messages and of the metadata."""
  return tuple(
    json.loads((storage.conv_dir(cid) / name).read_text(encoding="utf-8"))
    ["snapshot"] for name in ("messages.json", "meta.json"))


def _token(storage, cid):
  """The token of the save that wrote the transcript on disk."""
  return json.loads((storage.conv_dir(cid) / "messages.json").read_text(
    encoding="utf-8")).get("snapshot_token")


def _write_as_another_process(storage, cid, of_messages, of_meta, text,
                              stamped=True, unlocks=True):
  """Put a transcript that ends in ``text`` on disk, with these numbers, and
  nobody's marker. Each of its saves has a token of its own, unless they are
  those of an older program (``stamped=False``). With ``unlocks=False`` the
  marker stays as it is: their replace was stalled, and goes through now."""
  if unlocks:
    storage.clear_conversation_lock(cid)
  messages, meta = [storage.conv_dir(cid) / name
                    for name in ("messages.json", "meta.json")]
  doc = json.loads(messages.read_text(encoding="utf-8"))
  doc["messages"].append(json.loads(json.dumps(doc["messages"][0])))
  doc["messages"][-1]["content"][0]["data"]["text"] = text

  def stamp(part, number, token):
    part.pop("snapshot_token", None)
    part["snapshot"] = number
    if stamped:
      part["snapshot_token"] = token

  token = uuid.uuid4().hex
  stamp(doc, of_messages, token)
  stamp(doc["meta"], of_messages, token)
  doc["messages"] = doc.pop("messages")   # last, as a save writes it
  messages.write_text(json.dumps(doc), encoding="utf-8")
  if of_meta != of_messages:
    stamp(doc["meta"], of_meta, uuid.uuid4().hex)
  meta.write_text(json.dumps(doc["meta"]), encoding="utf-8")


def _replace_that(lands, name="messages.json", times=1):
  """While this lasts the replace of ``name`` raises, as often as ``times``
  says. With ``lands`` it was made all the same: a server on the network has
  renamed the file, its answer was lost, and the request that was sent again
  finds nothing to rename."""
  real = storage_module._atomic_replace
  raised = []

  def replace(tmp_path, path):
    if Path(str(path)).name != name or len(raised) == times:
      return real(tmp_path, path)
    raised.append(path)
    if lands:
      real(tmp_path, path)
    raise FileNotFoundError(errno.ENOENT, "injected")

  return _patched(storage_module, "_atomic_replace", replace)


def _save_that_raises(storage, conv, lease):
  try:
    storage.save(conv, reindex=False, lease=lease)
  except FileNotFoundError as e:
    assert "injected" in str(e), e
  else:
    raise AssertionError("the save did not fail")


def _save_held_up(storage, conv, lease, late):
  """A save whose replace raises and was not made. ``late`` gets the file, for
  ``_carried_out``: the server renames it after all, much later."""

  def kept(tmp_path, path):
    shutil.copyfile(str(tmp_path), str(late))
    raise FileNotFoundError(errno.ENOENT, "injected")

  with _patched(storage_module, "_atomic_replace", kept):
    _save_that_raises(storage, conv, lease)


def _carried_out(storage, cid, late):
  os.replace(str(late), str(storage.conv_dir(cid) / "messages.json"))


def _texts_on_disk(storage, cid):
  """What the messages on disk say, without a load, which storage would take
  note of."""
  doc = json.loads((storage.conv_dir(cid) / "messages.json").read_text(
    encoding="utf-8"))
  return [m["content"][0]["data"]["text"] for m in doc["messages"]]


def exercise_a_save_that_raised_and_is_on_disk_all_the_same_is_ours():
  """The replace of a file took effect, and was reported as failed. The save
  has failed as far as its caller knows. What is on disk is ours all the same:
  whoever looks at it next, no later save is refused for it. A conversation
  that another process has saved since is still left alone."""
  for name in ("messages.json", "meta.json"):
    for looked_at_by in ("a save", "a poll", "an unlocked poll", "a load",
                         "a new lease"):
      where = (name, looked_at_by)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        conv.append(_text("assistant", "two"))
        with _replace_that(lands=True, name=name):
          _save_that_raises(storage, conv, lease)
        assert _numbers(storage, cid)[0] == 2, where
        if looked_at_by == "a new lease":
          storage.release_lease(lease)
          _status, lease = storage.acquire_lease(cid)
        elif looked_at_by == "a load":
          assert _texts(storage.load(cid)) == ["one", "two"], where
        elif "poll" in looked_at_by:
          if "unlocked" in looked_at_by:
            storage.clear_conversation_lock(cid)
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert lease.behind is False, where
        for text in ("three", "four"):
          conv.append(_text("user", text))
          assert storage.save_snapshot(
            conv, reindex=False, lease=lease) == SAVE_WRITTEN, (
              "our own save was taken for another process's", where)
          assert lease.behind is False, where
        assert _texts(storage.load(cid)) == ["one", "two", "three", "four"]
        assert _numbers(storage, cid) == (4, 4), where
        # Once more, and this time another process goes on from what is there.
        with _replace_that(lands=True, name=name):
          _save_that_raises(storage, conv, lease)
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, text="THEIRS")
        assert storage.save(conv, lease=lease) is False, (
          "saved over what another process has saved", where)
        assert lease.behind is True, where
        assert _texts(storage.load(cid)) == [
          "one", "two", "three", "four", "THEIRS"], where


def exercise_what_is_ours_and_what_is_not_after_a_save_that_raised():
  """The transcript of such a save becomes the one this process holds when it
  is found, also if it was the first of all: what another process leaves
  damaged later is written over, as by anybody who has the conversation in
  memory. A save that did not raise leaves nothing behind: an older transcript
  of ours that somebody has put back is not the one we hold."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    with _replace_that(lands=True):
      try:
        storage.first_save(conv)
      except FileNotFoundError as e:
        assert "injected" in str(e), e
      else:
        raise AssertionError("the save did not fail")
    _status, lease = storage.acquire_lease(cid)
    assert lease.behind is False
    _write_as_another_process(storage, cid, 5, 5, text="THEIRS")
    messages = storage.conv_dir(cid) / "messages.json"
    text = messages.read_text(encoding="utf-8")
    messages.write_text(text[:text.index('"messages":') + 40],
                        encoding="utf-8")
    assert storage.save(conv, lease=lease) is True
    assert _texts(storage.load(cid)) == ["one"]
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    messages = storage.conv_dir(cid) / "messages.json"
    older = messages.read_bytes()
    conv.append(_text("assistant", "two"))
    assert storage.save(conv, lease=lease) is True
    messages.write_bytes(older)
    assert storage.save(conv, lease=lease) is False
    assert lease.behind is True


def exercise_each_save_that_raised_can_be_the_one_on_disk():
  """Several saves in a row can raise, and any of them may have taken effect,
  also later than the ones after it. The next save is made whichever it was."""
  for landed in ("the first", "the second", "both", "neither"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      for this in ("the first", "the second"):
        conv.append(_text("user", this))
        # The metadata, which has not changed, is all that can be read when
        # the second save compares.
        with _replace_that(lands=landed in (this, "both")), \
             _unreadable("messages.json"):
          _save_that_raises(storage, conv, lease)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, landed
      conv.append(_text("user", "three"))
      assert storage.save(conv, lease=lease) is True, landed
      assert _texts(storage.load(cid)) == [
        "one", "the first", "the second", "three"], landed
  # The server carries it out when the next save is on disk already. What we
  # have in memory is newer, and goes over it.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    late = tmp / "late"

    def kept(tmp_path, path):
      shutil.copyfile(str(tmp_path), str(late))
      raise FileNotFoundError(errno.ENOENT, "injected")

    with _patched(storage_module, "_atomic_replace", kept):
      _save_that_raises(storage, conv, lease)
    conv.append(_text("assistant", "two"))
    assert storage.save(conv, lease=lease) is True
    os.replace(str(late), str(storage.conv_dir(cid) / "messages.json"))
    assert _texts(storage.load(cid)) == ["one"], "it is on disk now"
    conv.append(_text("user", "three"))
    assert storage.save(conv, lease=lease) is True
    assert _texts(storage.load(cid)) == ["one", "two", "three"]


def exercise_a_poll_beside_a_save_that_raises_and_is_on_disk():
  """A poll meets such a save on the worker's thread: it looks while the save
  is still inside its replace, or it has read the files then and decides when
  the save has raised, when a later one is written, or when what another
  process saved since has been loaded. It is misled in none of them."""
  for decides in ("before it raises", "after it raised", "after a later save",
                  "after a load"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      landed, may_raise, has_read, may_decide = [
        threading.Event() for _ in range(4)]
      real_replace = storage_module._atomic_replace
      real_disk = storage_module._transcript_on_disk

      def replace(tmp_path, path):
        real_replace(tmp_path, path)
        if threading.current_thread() is worker:
          landed.set()
          assert may_raise.wait(60)
          raise FileNotFoundError(errno.ENOENT, "injected")

      def read_and_wait(*args):
        found = real_disk(*args)
        if threading.current_thread() is poll and not has_read.is_set():
          has_read.set()
          assert may_decide.wait(120)
        return found

      conv.append(_text("assistant", "two"))
      failed = []

      def save():
        _save_that_raises(storage, conv, lease)
        failed.append(True)

      def ended(thread, go_on):
        go_on.set()
        thread.join(20)
        assert not thread.is_alive(), decides

      worker = threading.Thread(target=save, daemon=True)
      poll = threading.Thread(
        target=lambda: storage.defend_lease(lease), daemon=True)
      with _patched(storage_module, "_atomic_replace", replace), \
           _patched(storage_module, "_transcript_on_disk", read_and_wait):
        worker.start()
        try:
          assert landed.wait(10)
          storage.clear_conversation_lock(cid)
          poll.start()
          assert has_read.wait(10)
          if decides == "before it raises":
            ended(poll, may_decide)
            assert lease.behind is False, decides
          ended(worker, may_raise)
          assert failed == [True], decides
          if decides == "after a later save":
            conv.append(_text("user", "three"))
            assert storage.save(conv, lease=lease) is True
          elif decides == "after a load":
            storage.clear_conversation_lock(cid)
            save_in_another_process(tmp, cid, text="THEIRS")
            conv = storage.load(cid)
        finally:
          ended(poll, may_decide)
          ended(worker, may_raise)
      assert lease.behind is False, decides
      before = _texts(conv)
      conv.append(_text("user", "last"))
      assert storage.save(conv, lease=lease) is True, decides
      assert lease.behind is False, decides
      assert _texts(storage.load(cid)) == before + ["last"], decides


def exercise_a_poll_that_read_before_a_save_that_raised_is_not_misled():
  """A poll has read the files when a save on the worker's thread raises and
  is on disk all the same. The next save finds that one and goes on from it,
  and only then does the poll decide. What it has read was ours as well."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    has_read = threading.Event()
    may_decide = threading.Event()
    real_disk = storage_module._transcript_on_disk

    def read_and_wait(*args):
      found = real_disk(*args)
      if threading.current_thread() is poll and not has_read.is_set():
        has_read.set()
        assert may_decide.wait(60)
      return found

    def replace_once_the_poll_has_decided(tmp_path, path):
      may_decide.set()
      poll.join(20)
      assert not poll.is_alive()
      return real_replace(tmp_path, path)

    poll = threading.Thread(
      target=lambda: storage.defend_lease(lease), daemon=True)
    with _patched(storage_module, "_transcript_on_disk", read_and_wait):
      storage.clear_conversation_lock(cid)
      poll.start()
      try:
        assert has_read.wait(10)
        with _replace_that(lands=True):
          _save_that_raises(storage, conv, lease)
        with _patched(storage_module, "_atomic_replace",
                      replace_once_the_poll_has_decided) as real_replace:
          assert storage.save(conv, reindex=False, lease=lease) is True
      finally:
        may_decide.set()
        poll.join(20)
    assert lease.behind is False, "a false alarm, and a send would obey it"
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is False and storage.own_lock_intact(cid)


def exercise_a_save_that_raised_is_not_ours_once_the_conversation_is_loaded():
  """The replace of a save raised and was not made. Then the conversation is
  loaded again, so nothing in this process has what that save was to write any
  more. The server carries it out only now. The turn in it is on disk and
  nowhere else: it is not written over, and the next load brings it back."""
  for loaded in ("a switch away and back", "a reload", "a new lease, a load"):
    for looked_at_by in ("a save", "a poll", "a new lease"):
      for saved_since in (False, True):
        where = (loaded, looked_at_by, saved_since)
        with _project() as (tmp, storage, _log):
          conv = _conv("one")
          cid = conv.meta.id
          _status, lease = storage.first_save(conv)
          conv.append(_text("assistant", "hours of work"))
          _save_held_up(storage, conv, lease, tmp / "late")
          if loaded == "a reload":
            conv = storage.load(cid)
          else:
            storage.release_lease(lease)
            if loaded == "a switch away and back":
              conv = storage.load(cid)
            _status, lease = storage.acquire_lease(cid)
            if loaded == "a new lease, a load":
              conv = storage.load(cid)
          assert _texts(conv) == ["one"] and lease.behind is False, where
          if saved_since:
            assert storage.save(conv, lease=lease) is True, where
          _carried_out(storage, cid, tmp / "late")
          if looked_at_by == "a poll":
            storage.clear_conversation_lock(cid)
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
            assert lease.behind is True, where
          elif looked_at_by == "a new lease":
            storage.release_lease(lease)
            _status, lease = storage.acquire_lease(cid)
            assert lease.behind is True, where
          conv.append(_text("user", "the next question"))
          refused = storage.save_snapshot(conv, lease=lease)
          assert refused == SAVE_REFUSED, (
            "a turn that nothing here has was written over", where)
          assert "since it was opened here" in refused.reason, refused.reason
          assert _texts_on_disk(storage, cid) == ["one", "hours of work"], where
          conv = storage.load(cid)
          assert _texts(conv) == ["one", "hours of work"], where
          assert lease.behind is False, where
          assert storage.save(conv, lease=lease) is True, where


def exercise_a_poll_and_a_load_that_cross_each_other():
  """A poll and a load both read the files under no lock and say later what
  they have found. Whichever has read first, and whichever comes to a decision
  last, the lease ends up behind if what is on disk is not what was loaded, and
  only then."""
  real_disk = storage_module._transcript_on_disk
  real_note = ConversationStorage._note_loaded

  # The poll has read a save of ours that raised and is on disk. Before it
  # decides, another process saves, and that is loaded. The save it has read is
  # no longer ours, and no longer there either.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    conv.append(_text("assistant", "two"))
    with _replace_that(lands=True):
      _save_that_raises(storage, conv, lease)
    loads = []

    def disk_then_load(*args):
      found = real_disk(*args)
      if not loads:
        loads.append(None)
        _write_as_another_process(storage, cid, 5, 5, text="THEIRS")
        loads[0] = storage.load(cid)
      return found

    storage.clear_conversation_lock(cid)
    with _patched(storage_module, "_transcript_on_disk", disk_then_load):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert _texts(loads[0]) == ["one", "two", "THEIRS"]
    assert lease.behind is False, "a false alarm, and a send would obey it"
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is False and storage.own_lock_intact(cid)
    assert storage.save(loads[0], lease=lease) is True

  # The poll has begun and not read yet when the conversation is loaded. What
  # it reads then is a save made after that load. A poll that comes with our
  # marker in place looks at the files only because it owes it.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    with _unreadable("messages.json", "meta.json"):
      assert storage.save(conv, lease=lease) is False
    loads = []

    def load_then_disk(*args):
      if not loads:
        loads.append(None)
        loads[0] = storage.load(cid)
        _write_as_another_process(
          storage, cid, 5, 5, text="THEIRS", unlocks=False)
      return real_disk(*args)

    with _patched(storage_module, "_transcript_on_disk", load_then_disk):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert _texts(loads[0]) == ["one"]
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True, "a turn would run that cannot be saved"

  # The load has read, and not said so yet. A save of ours that raised before
  # is carried out now, and a poll finds it. The poll decides first, or last.
  for last in ("the load", "the poll"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "hours of work"))
      _save_held_up(storage, conv, lease, tmp / "late")
      polls = []

      def note(self, *args):
        _carried_out(storage, cid, tmp / "late")
        storage.clear_conversation_lock(cid)

        def disk(*of):
          found = real_disk(*of)
          polls.append(found)
          if len(polls) == 1 and last == "the poll":
            real_note(self, *args)
          return found

        with _patched(storage_module, "_transcript_on_disk", disk):
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, last
        if last == "the load":
          real_note(self, *args)

      with _patched(ConversationStorage, "_note_loaded", note):
        loaded = storage.load(cid)
      assert polls and _texts(loaded) == ["one"], last
      assert lease.behind is True, (
        "what is on disk is not what was loaded", last)
      assert storage.save(loaded, lease=lease) is False, last
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, last
      assert lease.behind is True and not _marker(storage, cid).exists(), last
      assert _texts_on_disk(storage, cid) == ["one", "hours of work"], last


def exercise_a_load_beside_the_holder_does_not_disown_its_saves():
  """Somebody else in the process loads the conversation, and nobody goes on
  with what that returns. The holder still has its own, and its next save is
  made: also if one of its saves raised and is on disk, before that load or
  while it was reading, or gets there after it. If another save of the holder
  is written during the load, what the load returns is the older one, and
  changes nothing."""
  real_note = ConversationStorage._note_loaded
  real_read = storage_module._read_json
  for when in ("after it raised, and it is on disk", "after it raised",
               "it raises while the load reads",
               "it raises during the load", "it is inside its replace",
               "it raised, and the next one is written while the load reads",
               "it raises, and was inside its replace when the load began"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "two"))
      other = ConversationStorage(tmp, log=null_out())

      def raises():
        with _replace_that(lands=when != "after it raised"):
          _save_that_raises(storage, conv, lease)

      def loads(just_before_it_returns=None):

        def note(self, *args):
          if just_before_it_returns is not None:
            just_before_it_returns()
          real_note(self, *args)

        with _patched(ConversationStorage, "_note_loaded", note):
          return _texts(other.load(cid))

      def loads_while(happens):
        # Between the two files, so when the load has begun and is not over.
        todo = [happens]

        def read(*args, **kwargs):
          doc = real_read(*args, **kwargs)
          if todo:
            todo.pop()()
          return doc

        with _patched(storage_module, "_read_json", read):
          return loads()

      def is_written():
        assert storage.save(conv, reindex=False, lease=lease) is True, when

      if when.startswith("after it raised"):
        raises()
        assert loads() == ["one"] + ["two"] * when.endswith("on disk"), when
      elif when == "it raises while the load reads":
        assert loads_while(raises) == ["one"], when
      elif when.startswith("it raised, and the next one is written"):
        _save_held_up(storage, conv, lease, tmp / "late")
        assert loads_while(is_written) == ["one"], when
        _carried_out(storage, cid, tmp / "late")
      elif when == "it raises during the load":
        assert loads(raises) == ["one"], when
      else:
        with _stalled_save(storage, conv, lease,
                           ends="raises, and is on disk") as resume:
          if when == "it is inside its replace":
            assert loads() == ["one"], when
            resume()
          else:
            assert loads(resume) == ["one"], when
      storage.clear_conversation_lock(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, when
      assert lease.behind is False, (
        "the holder is told to load what it has", when)
      conv.append(_text("user", "three"))
      assert storage.save(conv, lease=lease) is True, (
        "a save was refused for a load beside it", when)
      assert _texts_on_disk(storage, cid) == ["one", "two", "three"], when


def exercise_only_the_last_saves_that_raised_are_remembered():
  """On a disk that stays full every autosave of a long run raises. The process
  keeps the tokens of the last ones. An older one that is carried out after
  all is not known for ours any more: a save is refused, and nothing is written
  over."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    kept = storage_module._RAISED_KEPT
    for i in range(kept + 1):
      conv.messages[1:] = [_text("assistant", "save %d" % i)]
      _save_held_up(storage, conv, lease, tmp / ("late %d" % i))
    entry = storage_module._order_for(storage._order_key(cid))
    assert len(entry.raised) == kept, len(entry.raised)
    # The oldest one that is still known, and the newest.
    for i in (1, kept):
      _carried_out(storage, cid, tmp / ("late %d" % i))
      assert storage.save(conv, reindex=False, lease=lease) is True, i
    _carried_out(storage, cid, tmp / "late 0")
    assert storage.save(conv, reindex=False, lease=lease) is False
    assert lease.behind is True
    assert _texts(storage.load(cid)) == ["one", "save 0"]


def exercise_two_transcripts_with_one_number_are_told_apart():
  """A replace stalls, and meanwhile another process takes the conversation,
  saves it and leaves. Both saves were given the same number. The process
  whose transcript was written over finds that out when it comes back, and
  does not write over the other one in its turn."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    real = storage_module._atomic_replace
    theirs = []

    def stalled(tmp_path, path):
      if not theirs:
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, text="THEIRS")
        theirs.append((_numbers(storage, cid)[0], _token(storage, cid)))
      return real(tmp_path, path)

    conv.append(_text("assistant", "two"))
    with _patched(storage_module, "_atomic_replace", stalled):
      assert storage.save(conv, lease=lease) is True
    (number, token), = theirs
    assert _numbers(storage, cid) == (number, number), "the case is another one"
    assert token and _token(storage, cid) and token != _token(storage, cid)
  # From the side of the other one: what it has saved is no longer there.
  for looked_at_by in ("a poll", "a save", "a new lease", "the metadata"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      number = _numbers(storage, cid)[0]
      _write_as_another_process(storage, cid, number, number, text="THEIRS")
      conv.append(_text("assistant", "mine"))
      if looked_at_by == "a poll":
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert lease.behind is True, looked_at_by
        assert not _marker(storage, cid).exists()
      elif looked_at_by == "a new lease":
        storage.release_lease(lease)
        _status, lease = storage.acquire_lease(cid)
        assert lease.behind is True, looked_at_by
      with contextlib.nullcontext() if looked_at_by != "the metadata" \
           else _unreadable("messages.json"):
        assert storage.save(conv, lease=lease) is False, (
          "saved over what another process has saved", looked_at_by)
      assert lease.behind is True, looked_at_by
      loaded = storage.load(cid)
      assert _texts(loaded) == ["one", "THEIRS"], looked_at_by
      assert lease.behind is False, looked_at_by
      assert storage.save(loaded, lease=lease) is True, looked_at_by


def exercise_a_transcript_with_no_token_is_known_by_its_number():
  """Files that an older program wrote have a number and no token, or
  neither. For those the number decides, as far as it goes."""
  for number in (7, 0):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      save_and_release(storage, conv)
      _write_as_another_process(
        storage, cid, number, number, text="OLD", stamped=False)
      assert _token(storage, cid) is None
      loaded = storage.load(cid)
      _status, lease = storage.acquire_lease(cid)
      assert lease.behind is False, number
      storage.clear_conversation_lock(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is False, number
      # A program that has tokens came in between. That its number is the same
      # one shows nothing: what we have loaded had no token.
      _write_as_another_process(storage, cid, number, number, text="THEIRS")
      assert storage.save(loaded, lease=lease) is False, number
      loaded = storage.load(cid)
      assert _texts(loaded) == ["one", "OLD", "THEIRS"], number
      assert storage.save(loaded, lease=lease) is True, number
      # Our own save has a token. An older program saves after it.
      ours, _of_meta = _numbers(storage, cid)
      assert _token(storage, cid)
      _write_as_another_process(
        storage, cid, ours + 1, ours + 1, text="OLD", stamped=False)
      assert storage.save(loaded, lease=lease) is False, number
      assert lease.behind is True, number
      loaded = storage.load(cid)
      assert storage.save(loaded, lease=lease) is True, number
      # The number is all there is to go by, and it is that of our last one.
      ours, _of_meta = _numbers(storage, cid)
      _write_as_another_process(
        storage, cid, ours, ours, text="OLD", stamped=False)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is False, number
      # The number of a save of ours that raised is no such number. That save
      # had a token, so what is on disk without one is not that save.
      loaded = storage.load(cid)
      with _replace_that(lands=False):
        _save_that_raises(storage, loaded, lease)
      _write_as_another_process(
        storage, cid, ours + 1, ours + 1, text="OLD", stamped=False)
      assert storage.save(loaded, lease=lease) is False, number
      assert lease.behind is True, number


@contextlib.contextmanager
def _paused_poll(storage, lease, published):
  """Run ``defend_lease`` on a thread named ``poll`` until it has put the
  marker there, and before it looks at the files once more. ``published`` is
  called just before it does. Yields ``resume()``, which lets it go on and
  returns what it returned."""
  there = threading.Event()
  go_on = threading.Event()
  real_publish = ConversationStorage._publish_marker

  def publish(self, p):
    if threading.current_thread().name != "poll":
      return real_publish(self, p)
    published()
    answer = real_publish(self, p)
    there.set()
    assert go_on.wait(120)
    return answer

  results = []
  thread = threading.Thread(
    name="poll", daemon=True,
    target=lambda: results.append(storage.defend_lease(lease)))

  def resume():
    go_on.set()
    thread.join(20)
    assert not thread.is_alive()
    return results[0]

  with _patched(ConversationStorage, "_publish_marker", publish):
    thread.start()
    try:
      assert there.wait(120), "the poll did not publish the marker"
      yield resume
    finally:
      go_on.set()
      thread.join(20)


def _poll_cannot_read(storage):
  """While this lasts the looks of the thread ``poll`` at the files fail."""
  real_disk = storage_module._transcript_on_disk

  def disk(*args):
    if threading.current_thread().name == "poll":
      raise OSError(errno.EIO, "injected")
    return real_disk(*args)

  return _patched(storage_module, "_transcript_on_disk", disk)


def exercise_the_marker_stays_while_a_save_of_ours_is_inside_its_replace():
  """A poll has put the marker back and looks at the files once more, while a
  save of ours on the worker's thread stalls inside its replace. Without the
  marker another process would be let in, and what it saves would be written
  over when the replace goes through. So the marker stays if the files cannot
  be read just then, and also if they show that the other process was there
  before the marker was."""
  for look in ("fails", "finds another transcript"):
    for replace_fails in (False, True):
      where = (look, replace_fails)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        conv.append(_text("assistant", "two"))
        compared, may_go_on, inside, may_replace = [
          threading.Event() for _ in range(4)]
        real_replace = storage_module._atomic_replace
        real_state = storage_module._marker_state
        entry = storage_module._order_for(storage._order_key(cid))

        def replace(tmp_path, path):
          if threading.current_thread() is worker and not inside.is_set():
            inside.set()
            assert may_replace.wait(120)
            if replace_fails:
              raise FileNotFoundError(errno.ENOENT, "injected")
          return real_replace(tmp_path, path)

        def marker_state(path):
          # What a save asks between its comparison and its replaces.
          if threading.current_thread() is worker \
             and entry.write_lock.locked() and not compared.is_set():
            compared.set()
            assert may_go_on.wait(120)
          return real_state(path)

        results = []

        def save():
          try:
            results.append(storage.save_snapshot(
              conv, reindex=False, lease=lease))
          except FileNotFoundError as e:
            assert "injected" in str(e), e
            results.append("raised")

        def before_the_marker():
          if look != "fails":
            save_in_another_process(tmp, cid, text="THEIRS")

        worker = threading.Thread(target=save, daemon=True)
        with contextlib.ExitStack() as during:
          during.callback(worker.join, 20)
          during.callback(may_replace.set)
          during.callback(may_go_on.set)
          during.enter_context(
            _patched(storage_module, "_atomic_replace", replace))
          during.enter_context(
            _patched(storage_module, "_marker_state", marker_state))
          worker.start()
          assert compared.wait(10), where
          storage.clear_conversation_lock(cid)
          with _paused_poll(storage, lease, before_the_marker) as resume:
            may_go_on.set()
            assert inside.wait(10), where
            with _poll_cannot_read(storage) if look == "fails" \
                 else contextlib.nullcontext():
              assert resume() == LOCK_ACQUIRED, where
          assert storage.own_lock_intact(cid), (
            "taken back while our save was inside its replace", where)
          assert _acquire_in_another_process(tmp, cid) == \
            "STATUS=%s LEASE=False" % LOCK_HELD, where
          may_replace.set()
          worker.join(20)
          assert not worker.is_alive(), where
        assert results == [
          "raised" if replace_fails else SAVE_WRITTEN], (where, results)
        # The next poll settles it. The marker goes only if the transcript on
        # disk is not ours.
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        theirs = replace_fails and look != "fails"
        assert lease.behind is theirs, where
        assert _marker(storage, cid).exists() != theirs, where
        on_disk = ["one"] if replace_fails else ["one", "two"]
        assert _texts(storage.load(cid)) == on_disk + ["THEIRS"] * theirs


@contextlib.contextmanager
def _stalled_save(storage, conv, lease, at="messages.json", ends="is written"):
  """Run a save of ``conv`` on a thread of its own until it is inside its
  replace of the file ``at``. Yields ``resume()``, which lets the replace go
  on, returns when the save is over, and says what became of it. By ``ends``
  the replace is made and returns, or it raises: ``raises``, and ``raises,
  and is on disk``."""
  inside = threading.Event()
  go_on = threading.Event()
  real_replace = storage_module._atomic_replace
  results = []

  def replace(tmp_path, path):
    if threading.current_thread() is not worker \
       or Path(str(path)).name != at:
      return real_replace(tmp_path, path)
    inside.set()
    assert go_on.wait(120)
    if ends != "raises":
      real_replace(tmp_path, path)
    if ends != "is written":
      raise FileNotFoundError(errno.ENOENT, "injected")

  def save():
    try:
      results.append(storage.save_snapshot(conv, reindex=False, lease=lease))
    except FileNotFoundError as e:
      assert "injected" in str(e), e
      results.append("raised")

  def resume():
    go_on.set()
    worker.join(20)
    assert not worker.is_alive()
    return results[0]

  worker = threading.Thread(target=save, daemon=True)
  with _patched(storage_module, "_atomic_replace", replace):
    worker.start()
    try:
      assert inside.wait(20), "the save did not come to its replace"
      yield resume
    finally:
      go_on.set()
      worker.join(20)


def exercise_the_marker_is_put_back_while_a_save_of_ours_is_inside_its_replace():
  """A save of ours stalls inside its replace, the conversation is unlocked,
  and another process takes it, saves it and leaves. Our next look finds that
  save, or cannot read the files. The marker is put back all the same: if that
  process came back now, what it saves would be written over when our replace
  goes through. When the save is over it is settled whose transcript is on
  disk, and with that whether the marker may stay."""
  cases = [(look, by, ends, 1)
           for look in ("finds their save", "fails")
           for by in ("a poll", "the next save")
           for ends in ("is written", "raises", "raises, and is on disk")]
  # With two saves of the other process its number is not the one of ours.
  cases.append(("finds their save", "a poll", "is written", 2))
  for where in cases:
    look, by, ends, times = where
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "two"))
      entry = storage_module._order_for(storage._order_key(cid))
      entry.write_lock = _AnnouncedLock()
      follower = threading.Thread(daemon=True, target=lambda: (
        storage.save_snapshot(conv, reindex=False, lease=lease)))
      with _stalled_save(storage, conv, lease, ends=ends) as resume:
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, times=times, text="THEIRS")
        with _unreadable("messages.json", "meta.json") if look == "fails" \
             else contextlib.nullcontext():
          if by == "a poll":
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          else:
            follower.start()
            assert entry.write_lock.waited.wait(20), where
        assert storage.own_lock_intact(cid) and lease.has_marker, (
          "another process is let in while our save is inside its replace",
          where)
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=False" % LOCK_HELD, where
        assert resume() == (
          SAVE_WRITTEN if ends == "is written" else "raised"), where
        if by == "the next save":
          follower.join(20)
          assert not follower.is_alive(), where
      ours = ends != "raises"
      if ends == "is written":
        assert lease.behind is False, (
          "the transcript on disk is our own", where)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
      assert lease.behind is not ours, where
      assert storage.own_lock_intact(cid) is ours, where
      # It is settled.
      with _patched(storage_module, "_transcript_on_disk", None), \
           _patched(ConversationStorage, "_remove_our_marker", None):
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
      assert _texts(storage.load(cid)) == (
        ["one", "two"] if ours else ["one", "THEIRS"]), where


def exercise_a_save_of_ours_that_lands_ends_being_behind():
  """What a poll finds while a save of ours is inside its replace is no longer
  there when that save is over. A holder that went by the older answer would
  refuse a send, and load, for nothing. A save that another process made after
  the messages were replaced is still there, and stays the answer."""
  # The other process still holds the conversation when the poll looks, so no
  # marker is put back that would bring the lease before storage again.
  for ends in ("is written", "raises, and is on disk", "raises"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "two"))
      with _stalled_save(storage, conv, lease, ends=ends) as resume:
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, text="THEIRS")
        with held_by_another_process(storage, cid):
          assert storage.defend_lease(lease) == LOCK_HELD
          assert lease.behind is True, ends
        resume()
      if ends == "is written":
        assert lease.behind is False, "the transcript on disk is our own"
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is (ends == "raises"), ends
      assert storage.own_lock_intact(cid) == (ends != "raises"), ends
  # The messages are replaced, and the other process saves before the metadata
  # is.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    conv.append(_text("assistant", "two"))
    with _stalled_save(storage, conv, lease, at="meta.json") as resume:
      storage.clear_conversation_lock(cid)
      save_in_another_process(tmp, cid, text="THEIRS")
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is True and storage.own_lock_intact(cid)
      assert resume() == SAVE_WRITTEN
    assert lease.behind is True, "what they saved is on disk"
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True and not _marker(storage, cid).exists()
    assert _texts(storage.load(cid)) == ["one", "two", "THEIRS"]


def exercise_a_poll_that_decides_when_a_save_of_ours_is_over():
  """A poll reads another process's transcript while a save of ours is inside
  a replace, and decides when that save is over. What it has read may be gone
  by then, or not. It looks once more at the next call, which gets it right."""
  for at, ends, theirs in (
      ("messages.json", "is written", False),
      ("messages.json", "raises, and is on disk", False),
      ("messages.json", "raises", True), ("meta.json", "is written", True)):
    for look in (1, 2):                 # before the marker is there, and after
      where = (at, ends, look)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        conv.append(_text("assistant", "two"))
        real_disk = storage_module._transcript_on_disk
        looks = []
        with _stalled_save(storage, conv, lease, at=at, ends=ends) as resume:
          storage.clear_conversation_lock(cid)
          save_in_another_process(tmp, cid, text="THEIRS")

          def read_then_let_go(*args):
            found = real_disk(*args)
            looks.append(found)
            if len(looks) == look:
              resume()
            return found

          with _patched(storage_module, "_transcript_on_disk",
                        read_then_let_go):
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          assert len(looks) >= look, where
          if (at, ends, look) == ("messages.json", "is written", 2):
            assert storage.own_lock_intact(cid), (
              "taken back for what our own save has replaced", where)
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert lease.behind is theirs, where
        assert _marker(storage, cid).exists() is not theirs, where
        assert _texts(storage.load(cid)) == ["one"] + ["two"] * (
          ends != "raises") + ["THEIRS"] * theirs, where


def exercise_a_save_that_finds_itself_behind_settles_the_marker():
  """A headless run puts its marker back with a save, and cannot read the
  files just after. The save's own comparison can, and finds that another
  process has saved. The marker goes with that save: the next one can be hours
  away, and the user would be kept out until then."""
  for lost in ("unlocked", "never had one"):
    for faults in (1, 2):
      where = (lost, faults)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        if lost == "unlocked":
          _status, lease = storage.first_save(conv)
          storage.clear_conversation_lock(cid)
        else:
          save_and_release(storage, conv)
          lease = _without_a_marker(storage, cid)
        entry = storage_module._order_for(storage._order_key(cid))
        real_publish = ConversationStorage._publish_marker
        real_disk = storage_module._transcript_on_disk
        real_remove = ConversationStorage._remove_our_marker
        looks = []

        def publish(self, p):
          save_in_another_process(tmp, cid, text="THEIRS")
          looks.append("published")
          return real_publish(self, p)

        def disk(*args):
          if looks and looks.count("failed") < faults:
            looks.append("failed")
            raise OSError(errno.EIO, "injected")
          return real_disk(*args)

        def remove(self, conv_id):
          assert not entry.write_lock.locked(), "removed under the write lock"
          return real_remove(self, conv_id)

        conv.append(_text("assistant", "mine"))
        with _patched(ConversationStorage, "_publish_marker", publish), \
             _patched(ConversationStorage, "_remove_our_marker", remove), \
             _patched(storage_module, "_transcript_on_disk", disk):
          refused = storage.save_snapshot(conv, reindex=False, lease=lease)
          assert refused == SAVE_REFUSED, where
          # With the second fault the save could not compare either. The marker
          # stays, as long as nobody can tell.
          told = faults == 1
          words = "since it was opened here" if told else "cannot be read"
          assert words in refused.reason, (where, refused.reason)
          assert lease.behind is told, where
          assert storage.own_lock_intact(cid) is not told, (
            "the user is kept out until the next save", where)
          if not told:
            assert storage.save(conv, lease=lease) is False, where
        assert not _marker(storage, cid).exists(), where
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=True" % LOCK_ACQUIRED, where
        assert _texts(storage.load(cid)) == ["one", "THEIRS"], where


def exercise_a_save_that_finds_itself_behind_gives_the_marker_back():
  """Another process's replace stalls, the conversation is unlocked, and we
  hold it with a marker that nobody questions. Then their replace goes through.
  Our next save finds that and is refused, as is every one after it. A run
  never loads, so with its marker the user would be kept out for as long as it
  lasts. A window loads the conversation, and holds it again."""
  for taken in ("by a first save", "while behind, then loaded",
                "while behind, then saved"):
    for by in ("an autosave", "a save of the driver"):
      where = (taken, by)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        if taken == "by a first save":
          _status, lease = storage.first_save(conv)
        else:
          save_and_release(storage, conv)
          _write_as_another_process(storage, cid, 5, 5, text="THEIRS")
          _status, lease = storage.acquire_lease(cid)
          assert lease.behind is True, where
          if taken.endswith("loaded"):
            conv = storage.load(cid)
          else:                         # the user has deleted it meanwhile
            _deleted_by_another_process(storage, cid)
            assert storage.save(conv, lease=lease) is True, where
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert storage.own_lock_intact(cid) and not lease.behind, where
        _write_as_another_process(
          storage, cid, 90, 90, text="LATE", unlocks=False)
        turn = _turn(storage, lease, conv)
        for text in ("two", "three"):
          conv.append(_text("assistant", text))
          if by == "an autosave":
            assert turn.save_snapshot() is False, where
          else:
            assert storage.save(conv, lease=lease) is False, where
          assert lease.behind is True, where
          assert not _marker(storage, cid).exists(), (
            "the user is kept out by a run that can save nothing", where)
        if by == "an autosave":
          assert _acquire_in_another_process(tmp, cid) == \
            "STATUS=%s LEASE=True" % LOCK_ACQUIRED, where
        # A window loads it. The next look puts the marker back.
        loaded = storage.load(cid)
        assert _texts(loaded)[-1] == "LATE" and lease.behind is False, where
        if by == "an autosave":
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          assert storage.own_lock_intact(cid), where
        assert storage.save(loaded, lease=lease) is True, where
        assert storage.own_lock_intact(cid) and lease.has_marker, where
        storage.release_lease(lease)
        assert not _marker(storage, cid).exists(), where
  # The marker cannot be removed at that moment, or cannot be read. It goes at
  # the next look, a poll or a save.
  real_unlink = Path.unlink

  def in_use(path, *args, **kwargs):
    if path.name == ".open":
      raise PermissionError(errno.EACCES, "injected")
    return real_unlink(path, *args, **kwargs)

  for fault in ("in use", "unreadable"):
    for by in ("a poll", "a save"):
      where = (fault, by)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        _write_as_another_process(
          storage, cid, 90, 90, text="LATE", unlocks=False)
        with _patched(Path, "unlink", in_use) if fault == "in use" else \
             _patched(storage_module, "_marker_state",
                      lambda p: storage_module._MARKER_UNREADABLE):
          assert storage.save(conv, lease=lease) is False, where
        assert storage.own_lock_intact(cid) and lease.behind, where
        if by == "a poll":
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        else:
          assert storage.save(conv, lease=lease) is False, where
        assert not _marker(storage, cid).exists(), where


def exercise_files_that_are_json_and_no_documents_raise_nothing():
  """A file that was edited by hand or damaged can be a JSON list, a number or
  ``null``. Nobody can load such messages. A poll, a save, a new lease and a
  listing say what they say of any transcript that is not ours, and do not
  fail on it."""
  for text in ("[]", '["snapshot_token"]', "7", '"text"', "null"):
    for name in ("messages.json", "meta.json"):
      where = (text, name)
      with _project() as (tmp, storage, log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        (storage.conv_dir(cid) / name).write_text(text, encoding="utf-8")
        storage.clear_conversation_lock(cid)
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        theirs = name == "messages.json"
        assert lease.behind is theirs, where
        assert storage.save(conv, reindex=False, lease=lease) is (
          not theirs), where
        (storage.conv_dir(cid) / name).write_text(text, encoding="utf-8")
        storage.release_lease(lease)
        _status, lease = storage.acquire_lease(cid)
        assert lease.behind is theirs, where
        assert [m.title for m in storage.list_conversations()] == ["t"], where
        try:
          assert _texts(storage.load(cid)) == ["one"] and not theirs, where
        except Sorry:
          assert theirs, where


def exercise_a_marker_whose_second_look_failed_is_settled_at_the_next_call():
  """The files could not be read after the marker was put there, so nobody
  knows whether the lease may have it. It stays, and the next save or poll
  that can read them takes it back if another process has saved: a run that
  never loads would keep the user out until it ends."""
  for lost in ("unlocked", "never had one"):
    for by in ("a poll", "an autosave"):
      for saved_elsewhere in (True, False):
        where = (lost, by, saved_elsewhere)
        with _project() as (tmp, storage, _log):
          conv = _conv("one")
          cid = conv.meta.id
          if lost == "unlocked":
            _status, lease = storage.first_save(conv)
            storage.clear_conversation_lock(cid)
          else:
            save_and_release(storage, conv)
            lease = _without_a_marker(storage, cid)

          def before_the_marker():
            if saved_elsewhere:
              save_in_another_process(tmp, cid, text="THEIRS")

          with _paused_poll(storage, lease, before_the_marker) as resume:
            with _poll_cannot_read(storage):
              assert resume() == LOCK_ACQUIRED, where
          assert storage.own_lock_intact(cid) and lease.has_marker, where
          assert lease.behind is False, "nobody can tell yet"
          # Asked again while there is still no telling: as before.
          with _unreadable("messages.json", "meta.json"):
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
            assert storage.save(conv, lease=lease) is False, where
          assert storage.own_lock_intact(cid), where
          conv.append(_text("assistant", "mine"))
          if by == "a poll":
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          else:
            assert storage.save(conv, reindex=False, lease=lease) is (
              not saved_elsewhere), where
          assert lease.behind is saved_elsewhere, where
          assert _marker(storage, cid).exists() != saved_elsewhere, where
          # It is settled: a poll does not go to the files again, nor does it
          # look for a marker to remove.
          with _patched(storage_module, "_transcript_on_disk", None), \
               _patched(ConversationStorage, "_remove_our_marker", None):
            assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
          assert _marker(storage, cid).exists() != saved_elsewhere, where
          loaded = storage.load(cid)
          assert storage.save(loaded, lease=lease) is True, where
          assert storage.own_lock_intact(cid), where
          storage.release_lease(lease)
          assert not _marker(storage, cid).exists(), where


def exercise_a_marker_that_could_not_be_taken_back_goes_later():
  """Another process saved just before our marker was there, so the marker is
  taken back. On Windows it cannot be removed while somebody reads it, and
  where it cannot be read, nobody knows whose it is. The lease knows of it all
  the same: the next attempt removes it, or the release does, and the
  conversation does not stay locked for as long as this process lives."""
  real_unlink = Path.unlink

  def in_use(path, *args, **kwargs):
    if path.name == ".open":
      raise PermissionError(errno.EACCES, "injected")
    return real_unlink(path, *args, **kwargs)

  def refused(how):
    if how == "in use":
      return _patched(Path, "unlink", in_use)
    return _patched(storage_module, "_marker_state",
                    lambda p: storage_module._MARKER_UNREADABLE)

  for lost, how in (("never had one", "in use"), ("unlocked", "in use"),
                    ("never had one", "unreadable")):
    for by in ("the release", "a poll", "an autosave"):
      where = (lost, how, by)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        if lost == "unlocked":
          _status, lease = storage.first_save(conv)
          storage.clear_conversation_lock(cid)
        else:
          save_and_release(storage, conv)
          lease = _without_a_marker(storage, cid)
        with _paused_poll(storage, lease, lambda: save_in_another_process(
            tmp, cid, text="THEIRS")) as resume:
          with refused(how):
            assert resume() == LOCK_ACQUIRED, where
        assert storage.own_lock_intact(cid), "it was to stay behind"
        # The next attempt meets the same.
        with refused(how):
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert storage.own_lock_intact(cid), where
        assert lease.behind is True and lease.has_marker, where
        if by == "the release":
          storage.release_lease(lease)
        elif by == "a poll":
          assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        else:
          assert storage.save(conv, lease=lease) is False, where
        assert not _marker(storage, cid).exists(), (
          "nobody is let in as long as this process lives", where)
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=True" % LOCK_ACQUIRED, where
        assert _texts(storage.load(cid)) == ["one", "THEIRS"], where
  # Another process has the conversation by the time of the next attempt. Its
  # marker is not ours to remove.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    save_and_release(storage, conv)
    lease = _without_a_marker(storage, cid)
    with _paused_poll(storage, lease, lambda: save_in_another_process(
        tmp, cid, text="THEIRS")) as resume:
      with refused("in use"):
        assert resume() == LOCK_ACQUIRED
    with held_by_another_process(storage, cid) as marker:
      held = marker.read_text()
      assert storage.defend_lease(lease) == LOCK_HELD
      assert storage.save(conv, lease=lease) is False
      storage.release_lease(lease)
      assert marker.read_text() == held


def exercise_two_that_take_one_marker_back_leave_that_of_the_next_owner():
  """A poll and a save have both decided to take our marker back. The first
  one removes it, and another process takes the conversation at once. The
  second one looks again before it removes anything, and leaves the marker
  that is there now: without it a third process would be let in."""
  for first_by in ("a poll", "a save"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      storage.clear_conversation_lock(cid)
      marker = _marker(storage, cid)
      # A marker of ours that is to go: they saved, and it could not be removed.
      with _paused_poll(storage, lease, lambda: save_in_another_process(
          tmp, cid, text="THEIRS")) as resume:
        with _patched(storage_module, "_marker_state",
                      lambda p: storage_module._MARKER_UNREADABLE):
          resume()
      assert storage.own_lock_intact(cid) and lease.behind, first_by
      lock = _AnnouncedLock()
      storage_module._order_for(storage._order_key(cid)).marker_lock = lock
      about_to = threading.Event()
      go_on = threading.Event()
      real_unlink = Path.unlink
      taken = []

      def they_take_it_if_they_can():
        if not taken and not marker.exists():
          taken.append(during.enter_context(
            held_by_another_process(storage, cid)).read_text())

      def unlink(path, *args, **kwargs):
        if path.name != ".open" or threading.current_thread() is not first:
          return real_unlink(path, *args, **kwargs)
        about_to.set()                  # it has seen that the marker is ours
        assert go_on.wait(120)
        they_take_it_if_they_can()
        real_unlink(path, *args, **kwargs)
        they_take_it_if_they_can()

      def poll():
        assert storage.defend_lease(lease) in (LOCK_ACQUIRED, LOCK_HELD)

      def save():
        assert storage.save_snapshot(
          conv, reindex=False, lease=lease) == SAVE_REFUSED

      errors = []

      def run(act):
        try:
          act()
        except Exception as e:
          errors.append(e)
        lock.waited.set()               # it did not have to wait

      acts = [poll, save] if first_by == "a poll" else [save, poll]
      first, second = [
        threading.Thread(target=run, args=(act,), daemon=True) for act in acts]
      with contextlib.ExitStack() as during:
        with _patched(Path, "unlink", unlink):
          first.start()
          try:
            assert about_to.wait(20), first_by
            lock.waited.clear()
            second.start()
            assert lock.waited.wait(20), first_by
          finally:
            go_on.set()
            first.join(60)
            second.join(60)
        assert not first.is_alive() and not second.is_alive(), first_by
        assert not errors, (first_by, errors)
        assert taken, "nobody took the conversation"
        assert marker.exists() and marker.read_text() == taken[0], (
          "the marker of the next owner was removed", first_by)
        assert _acquire_in_another_process(tmp, cid) == \
          "STATUS=%s LEASE=False" % LOCK_HELD, first_by
        storage.release_lease(lease)
        assert marker.read_text() == taken[0], first_by


def exercise_a_marker_is_removed_when_the_write_lock_was_given_back():
  """A lease is given back while a save is inside its replace, and the removal
  of the marker is left to that save. It is made when the save has given its
  write lock back, however the save ends."""
  for ends in ("is written", "raises"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      entry = storage_module._order_for(storage._order_key(cid))
      real_unlink = Path.unlink
      removed = []

      def unlink(path, *args, **kwargs):
        if path.name == ".open":
          removed.append(entry.write_lock.locked())
        return real_unlink(path, *args, **kwargs)

      with _patched(Path, "unlink", unlink):
        with _stalled_save(storage, conv, lease, ends=ends) as resume:
          storage.release_lease(lease)
          assert storage.own_lock_intact(cid) and removed == [], ends
          assert storage.acquire_lease(cid) == (LOCK_HELD, None), ends
          resume()
      assert removed == [False], (ends, "under the write lock", removed)
      assert not _marker(storage, cid).exists(), ends
      status, lease = storage.acquire_lease(cid)
      assert status == LOCK_ACQUIRED and lease.has_marker, ends


def exercise_nobody_is_let_in_before_the_marker_is_gone():
  """A lease was given back, and its marker is about to be removed. The marker
  names the process, so the next owner in this process would take it for its
  own, and lose it to that removal. Whoever makes it, the next owner is refused
  until it is made, through this storage object and through another one."""
  for by in ("the release", "a save that is written", "a save that raises",
             "an attempt at the marker"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      other = ConversationStorage(tmp, log=null_out())
      real_unlink = Path.unlink
      answers = []

      def unlink(path, *args, **kwargs):
        if path.name == ".open":
          answers.extend(asked.acquire_lease(cid) for asked in (storage, other))
        return real_unlink(path, *args, **kwargs)

      with _patched(Path, "unlink", unlink):
        if by == "the release":
          storage.release_lease(lease)
        else:
          if by == "an attempt at the marker":
            storage.clear_conversation_lock(cid)
            left_to = _held_attempt(storage, lease, "after the marker",
                                    lambda: storage.defend_lease(lease))
          else:
            left_to = _stalled_save(
              storage, conv, lease,
              ends="raises" if "raises" in by else "is written")
          with left_to as resume:
            storage.release_lease(lease)
            assert answers == [], (by, "the marker went too early")
            resume()
      assert answers == [(LOCK_HELD, None)] * 2, (
        "let in before the marker of the former owner was gone", by, answers)
      assert not _marker(storage, cid).exists(), by
      status, second = other.acquire_lease(cid)
      assert status == LOCK_ACQUIRED and second.has_marker, by
      assert _marker(storage, cid).exists(), by


def exercise_a_save_between_the_marker_and_the_comparison_is_refused():
  """The poll finds that nobody else has saved, and goes to put our marker
  back. Another process saves and leaves just before it does. The poll compares
  once more with the marker in place, and takes it back. A worker's save that
  comes in between finds the marker ours; it makes the comparison itself, so it
  does not go over what the other process has saved."""
  for lost, worker_saves in (("unlocked", True), ("unlocked", False),
                             ("never had one", False)):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      if lost == "unlocked":
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
      else:
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid)
      conv.append(_text("assistant", "mine"))
      real_publish = ConversationStorage._publish_marker
      statuses = []

      def saved_elsewhere_then_published(self, p):
        save_in_another_process(tmp, cid, text="THEIRS")
        published = real_publish(self, p)
        assert published is True and self.own_lock_intact(cid)
        if worker_saves:
          statuses.append(
            storage.save_snapshot(conv, reindex=False, lease=lease))
        return published

      with _patched(ConversationStorage, "_publish_marker",
                    saved_elsewhere_then_published):
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert statuses == [SAVE_REFUSED] * worker_saves, statuses
      where = (lost, worker_saves)
      assert lease.behind is True, where
      assert not _marker(storage, cid).exists(), where
      assert lease.has_marker == (lost == "unlocked"), where
      assert _texts(storage.load(cid)) == ["one", "THEIRS"], where


def exercise_a_conversation_taken_during_the_comparison_is_left_alone():
  """The marker is the last thing a save looks at before its replace. One
  that another process takes while the save reads the files refuses it."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    conv.append(_text("assistant", "mine"))
    real_read = storage_module._read_json
    with contextlib.ExitStack() as during:

      def read(path, *args, **kwargs):
        doc = real_read(path, *args, **kwargs)
        if not storage.is_conversation_locked_by_other(cid):
          during.enter_context(held_by_another_process(storage, cid))
        return doc

      with _patched(storage_module, "_read_json", read):
        status = storage.save_snapshot(conv, reindex=False, lease=lease)
      assert storage.is_conversation_locked_by_other(cid), "it was not taken"
      assert status == SAVE_REFUSED, status
    assert _texts(storage.load(cid)) == ["one"]


def exercise_one_load_is_enough_in_every_state():
  """What counts is whether the transcript on disk is the one this process
  holds. Whatever the numbers on disk are, one load makes it so, and the
  lease that was behind can save."""
  # What is on disk after saves that stalled or died half way: the numbers of
  # the messages and of the metadata. This process has written 1 to 5.
  for numbers in ((6, 6), (7, 6), (6, 8), (2, 2), (2, 9), (3, 1), (0, 0)):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      for _ in range(4):
        assert storage.save(conv, lease=lease) is True
      assert _numbers(storage, cid) == (5, 5)
      _write_as_another_process(storage, cid, *numbers, text="THEIRS")
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert storage.save(conv, lease=lease) is False, (
        "an older transcript went over another one", numbers)
      assert lease.behind is True, numbers
      loaded = storage.load(cid)
      assert _texts(loaded) == ["one", "THEIRS"], numbers
      assert lease.behind is False, ("a load was not enough", numbers)
      # The poll agrees, and so does a save, with a number nobody has used.
      storage.clear_conversation_lock(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is False, numbers
      assert storage.save(loaded, lease=lease) is True, numbers
      written = _numbers(storage, cid)
      assert written[0] == written[1] > max(numbers + (5,)), (numbers, written)
      # The same for a process that starts now, with the lease first.
      storage.release_lease(lease)
      _write_as_another_process(storage, cid, *numbers, text="AGAIN")
      storage_module._orders.clear()
      later = ConversationStorage(tmp, log=null_out())
      _status, lease = later.acquire_lease(cid)
      assert lease.behind is True, numbers
      loaded = later.load(cid)
      assert lease.behind is False, ("a load was not enough", numbers)
      assert later.save(loaded, lease=lease) is True, numbers
      written = _numbers(later, cid)
      assert written[0] == written[1] > max(numbers), (numbers, written)
      assert _texts(later.load(cid)) == ["one", "THEIRS", "AGAIN"]


def _unreadable(*names):
  """``_read_json`` for a disk on which files of these names give an error."""
  real_read = storage_module._read_json

  def read(path, *args, **kwargs):
    if Path(str(path)).name in names:
      raise OSError(errno.EIO, "injected", str(path))
    return real_read(path, *args, **kwargs)

  return _patched(storage_module, "_read_json", read)


def exercise_files_that_cannot_be_read_say_nothing_about_who_saved():
  both = ("messages.json", "meta.json")
  with _project() as (tmp, storage, log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    conv.append(_text("assistant", "mine"))

    def poll():
      storage.clear_conversation_lock(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED

    # Nobody else saved. A poll that cannot tell raises no alarm; a save that
    # cannot tell is not made. Both are right again when the disk is.
    with _unreadable(*both):
      poll()
      assert lease.behind is False
      log.truncate(0)
      assert storage.save_snapshot(conv, lease=lease) == SAVE_REFUSED
      assert "files cannot be read" in log.getvalue(), log.getvalue()
      assert lease.behind is False
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
    # One of the two is enough. The metadata stands in for the messages.
    with _unreadable("meta.json"):
      assert storage.save(conv, reindex=False, lease=lease) is True
    with _unreadable("messages.json"):
      assert storage.save(conv, reindex=False, lease=lease) is True
    # Somebody else saved: a poll that cannot tell does not forget it.
    storage.clear_conversation_lock(cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    with _unreadable("messages.json"):
      poll()
      assert lease.behind is True, "the metadata tells"
    with _unreadable(*both):
      poll()
      assert lease.behind is True, "forgotten, because the disk had a fault"
      assert storage.save(conv, lease=lease) is False
      assert lease.behind is True
    assert storage.save(conv, lease=lease) is False
    assert _texts(storage.load(cid)) == ["one", "mine", "THEIRS"]
    # A switch loads, and the files cannot be read when it takes the lease.
    # The numbers go on from what was loaded all the same.
    storage.release_lease(lease)
    storage_module._orders.clear()
    before = max(_numbers(storage, cid))
    conv = storage.load(cid)
    with _unreadable(*both):
      _status, lease = storage.acquire_lease(cid)
    assert lease.behind is False
    assert storage.save(conv, lease=lease) is True
    assert _numbers(storage, cid) == (before + 1, before + 1), before
    # Files that are not there are no fault: the save makes them again.
    for name in both:
      (storage.conv_dir(cid) / name).unlink()
    poll()
    assert lease.behind is False
    assert storage.save(conv, lease=lease) is True


def exercise_a_comparison_that_failed_is_made_at_the_next_call():
  """A lease is taken, or a poll finds the marker gone, and what is on disk
  cannot be read. With the marker in place nothing else would send a later
  poll to the files: storage remembers that it has not compared yet."""
  both = ("messages.json", "meta.json")
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    storage.clear_conversation_lock(cid)
    save_in_another_process(tmp, cid, text="THEIRS")
    with _unreadable(*both):
      for _ in range(2):                # the second one fails as well
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert lease.behind is False
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True, "a turn would run that cannot be saved"
    # Once made it is not made at every poll.
    with _patched(storage_module, "_transcript_on_disk", None):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
    # A load that cannot look once more leaves the lease as it was, and the
    # next call finds that it is not behind.
    real_note = ConversationStorage._note_loaded

    def note(self, *args):
      with _unreadable(*both):
        return real_note(self, *args)

    with _patched(ConversationStorage, "_note_loaded", note):
      assert _texts(storage.load(cid)) == ["one", "THEIRS"]
    assert lease.behind is True
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is False
    # A lease that was taken while they could not be read.
    storage.release_lease(lease)
    save_in_another_process(tmp, cid, text="AGAIN")
    with _unreadable(*both):
      status, lease = storage.acquire_lease(cid)
      assert status == LOCK_ACQUIRED and lease.behind is False
      assert storage.own_lock_intact(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED
      assert lease.behind is False
    assert storage.defend_lease(lease) == LOCK_ACQUIRED
    assert lease.behind is True, "with the marker in place"
    with _patched(storage_module, "_transcript_on_disk", None):
      assert storage.defend_lease(lease) == LOCK_ACQUIRED


def exercise_a_damaged_transcript_is_written_over():
  """A ``messages.json`` that opens and is no JSON is no transcript: nobody
  can load it. A window that still has the conversation in memory writes its
  good copy over the damage, whatever ``meta.json`` says."""

  def damage(path, how):
    text = path.read_text(encoding="utf-8")
    path.write_text({
      "empty": "",
      "cut in its head": text[:30],
      "cut in its messages": text[:text.index('"messages":') + 40],
      "zeros": "\0" * len(text)}[how], encoding="utf-8")

  hows = ("empty", "cut in its head", "cut in its messages", "zeros")
  for beside in ("no metadata", "metadata one save older", "our metadata",
                 "damaged metadata", "another's metadata"):
    for how in hows:
      where = (beside, how)
      with _project() as (tmp, storage, _log):
        conv = _conv("one")
        cid = conv.meta.id
        _status, lease = storage.first_save(conv)
        messages, meta = [storage.conv_dir(cid) / name
                          for name in ("messages.json", "meta.json")]

        def damaged():
          if beside == "metadata one save older":
            real = storage_module._atomic_replace

            def half(tmp_path, path):
              if Path(str(path)).name == "meta.json":
                raise OSError("injected")
              return real(tmp_path, path)

            with _patched(storage_module, "_atomic_replace", half):
              try:
                storage.save(conv, lease=lease)
              except OSError as e:
                assert "injected" in str(e), e
              else:
                raise AssertionError("the save did not fail")
          elif beside == "another's metadata":
            _write_as_another_process(storage, cid, 50, 50, text="THEIRS")
          elif beside == "no metadata":
            meta.unlink()
          elif beside == "damaged metadata":
            meta.write_text("{ not json", encoding="utf-8")
          damage(messages, how)

        damaged()
        try:
          storage.load(cid)
        except Sorry:
          pass
        else:
          raise AssertionError(("it was not damaged", where))
        # A poll does not fail on it, nor does it send the user to load it.
        storage.clear_conversation_lock(cid)
        assert storage.defend_lease(lease) == LOCK_ACQUIRED, where
        assert lease.behind is False, where
        conv.append(_text("assistant", "two"))
        assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN, where
        assert _texts(storage.load(cid)) == ["one", "two"], where
        assert lease.behind is False, where
        numbers = _numbers(storage, cid)
        assert numbers[0] == numbers[1], (where, numbers)
        # Nor does a new lease, here or in a process that starts now.
        damaged()
        storage.release_lease(lease)
        status, lease = storage.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and lease.behind is False, where
        assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN, where
        damaged()
        storage.release_lease(lease)
        storage_module._orders.clear()
        status, lease = storage.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and lease is not None, where


def exercise_a_save_goes_by_its_own_comparison():
  """A poll on the GUI's thread that has read the files earlier decides late:
  after the worker's save has compared, and before it goes by the result. It
  says that nobody else saved, which was so when it read."""
  for lost in ("no marker so far", "unlocked twice"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      no_space = contextlib.nullcontext()
      if lost == "unlocked twice":
        _status, lease = storage.first_save(conv)
        storage.clear_conversation_lock(cid)
      else:
        save_and_release(storage, conv)
        lease = _without_a_marker(storage, cid)
        no_space = _no_marker()
      has_read = threading.Event()
      go_on = threading.Event()
      compared = []
      real_disk = storage_module._transcript_on_disk
      real_marker = storage_module._marker_state

      def read_and_wait(*args):
        found = real_disk(*args)
        if threading.current_thread() is poll:
          has_read.set()
          assert go_on.wait(60)
        return found

      entry = storage_module._order_for(storage._order_key(cid))

      def marker_state(path):
        # What a save asks for between its comparison and its decision, which
        # are both made under the write lock.
        if entry.write_lock.locked() and threading.current_thread() is not poll:
          compared.append(True)
          go_on.set()
          poll.join(10)
          assert not poll.is_alive()
        return real_marker(path)

      poll = threading.Thread(
        target=lambda: storage.defend_lease(lease), daemon=True)
      with no_space, \
           _patched(storage_module, "_transcript_on_disk", read_and_wait), \
           _patched(storage_module, "_marker_state", marker_state):
        poll.start()
        try:
          assert has_read.wait(10)
          storage.clear_conversation_lock(cid)
          save_in_another_process(tmp, cid, text="THEIRS")
          conv.append(_text("assistant", "mine"))
          status = storage.save_snapshot(conv, reindex=False, lease=lease)
          assert compared, "the save did not compare"
        finally:
          go_on.set()
          poll.join(10)
      assert status == SAVE_REFUSED, (lost, status)
      assert lease.behind is True, "the refusal was not passed on"
      assert not _marker(storage, cid).exists(), lost
      assert _texts(storage.load(cid)) == ["one", "THEIRS"], lost


class _AnnouncedLock:
  """A lock that sets ``waited`` when a thread finds it taken."""

  def __init__(self):
    self._lock = threading.Lock()
    self.waited = threading.Event()

  def __enter__(self):
    if not self._lock.acquire(blocking=False):
      self.waited.set()
      self._lock.acquire()

  def __exit__(self, *exc_info):
    self._lock.release()


def exercise_a_save_that_waited_compares_when_its_turn_comes():
  """A save waits behind another one of the conversation whose replace
  stalls. Meanwhile another process takes the conversation, saves it and
  leaves. What was on disk before the wait says nothing about it."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    entry = storage_module._order_for(storage._order_key(cid))
    entry.write_lock = _AnnouncedLock()
    stalled = threading.Event()
    go_on = threading.Event()
    real_replace = storage_module._atomic_replace

    def replace(tmp_path, path):
      real_replace(tmp_path, path)
      if threading.current_thread().name == "first" \
         and Path(str(path)).name == "meta.json":
        stalled.set()
        assert go_on.wait(60)

    results = {}

    def save():
      results[threading.current_thread().name] = storage.save_snapshot(
        conv, reindex=False, lease=lease)

    first, second = [threading.Thread(name=name, target=save, daemon=True)
                     for name in ("first", "second")]
    with _patched(storage_module, "_atomic_replace", replace):
      first.start()
      try:
        assert stalled.wait(10)
        conv.append(_text("assistant", "mine"))
        second.start()
        assert entry.write_lock.waited.wait(10)
        storage.clear_conversation_lock(cid)
        save_in_another_process(tmp, cid, text="THEIRS")
      finally:
        go_on.set()
        first.join(10)
        second.join(10)
    assert results == {"first": SAVE_WRITTEN, "second": SAVE_REFUSED}, results
    assert _texts(storage.load(cid)) == ["one", "THEIRS"]


def exercise_a_save_and_a_load_wait_for_a_file_that_is_in_use():
  """On Windows a file that another program holds open is tried again. A save
  does so before it decides, and a load before it says that the lease is no
  longer behind. A poll and a new lease, which only pass on what they find,
  take no for an answer."""

  class WindowsOs:
    name = "nt"

    def __getattr__(self, attribute):
      return getattr(os, attribute)

  import builtins
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    busy = {}
    waits = []

    def open_file(path, *args, **kwargs):
      name = Path(str(path)).name
      if busy.get(name, 0) > 0:
        busy[name] -= 1
        raise PermissionError(errno.EACCES, "in use")
      return builtins.open(path, *args, **kwargs)

    real_sleep = storage_module.time.sleep
    storage_module.open = open_file
    storage_module.time.sleep = waits.append
    try:
      with _patched(storage_module, "os", WindowsOs()):
        # In use for the first two tries.
        busy.update({"messages.json": 2, "meta.json": 2})
        assert storage.save(conv, reindex=False, lease=lease) is True, \
          "a file that was in use for a moment refused the save"
        assert len(waits) == 4, waits
        del waits[:]
        busy.update({"messages.json": 2, "meta.json": 2})
        storage.clear_conversation_lock(cid)
        assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert waits == [], "the poll waited"
        storage.release_lease(lease)
        busy.update({"messages.json": 2, "meta.json": 2})
        status, lease = storage.acquire_lease(cid)
        assert status == LOCK_ACQUIRED and waits == [], "the lease waited"
        busy.clear()
        assert storage.save(conv, reindex=False, lease=lease) is True
        # Saved elsewhere, and loaded here: in use when the load looks once
        # more at what is on disk.
        _write_as_another_process(storage, cid, 90, 90, text="THEIRS")
        assert storage.save(conv, reindex=False, lease=lease) is False
        assert lease.behind is True
        real_note = ConversationStorage._note_loaded

        def in_use_again(self, *args):
          busy.update({"messages.json": 2, "meta.json": 2})
          return real_note(self, *args)

        with _patched(ConversationStorage, "_note_loaded", in_use_again):
          assert _texts(storage.load(cid)) == ["one", "THEIRS"]
        assert lease.behind is False, "a load did not clear it"
    finally:
      storage_module.time.sleep = real_sleep
      del storage_module.open


def exercise_our_own_save_is_not_taken_for_another_process_s():
  """A poll and a load read the files under no lock. A save of ours that ends
  after they have read, and before they decide, leaves them with a number that
  is no longer on disk."""
  # The poll has read; our save is made; the poll decides.
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    real_read = storage_module._read_json
    saves = []

    def read_then_save(path, *args, **kwargs):
      doc = real_read(path, *args, **kwargs)
      if not saves and Path(str(path)).name == name \
         and storage.own_lock_intact(cid) == with_marker:
        saves.append(None)
        saves[0] = storage.save(conv, reindex=False, lease=lease)
      return doc

    # The poll compares before it puts the marker back, and after.
    for with_marker in (False, True):
      for name in ("messages.json", "meta.json"):
        where = (with_marker, name)
        del saves[:]
        with _patched(storage_module, "_read_json", read_then_save):
          storage.clear_conversation_lock(cid)
          assert storage.defend_lease(lease) == LOCK_ACQUIRED
        assert saves == [True], (where, saves)
        assert lease.behind is False, where
        assert storage.own_lock_intact(cid), where
    # A load has read the messages; our save is made; the load returns.
    name = "messages.json"
    del saves[:]
    with _patched(storage_module, "_read_json", read_then_save):
      storage.load(cid)
    assert saves == [True], saves
    assert lease.behind is False
    assert storage.save(conv, lease=lease) is True, \
      "a late load made our own transcript another process's"


def exercise_a_lease_taken_before_the_load_saves_after_it():
  """Startup restore and a rename in the list take the lease of a
  conversation this process has never loaded, then load it, then save."""
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    save_and_release(storage, conv)
    save_in_another_process(tmp, cid, times=3, text="THEIRS")
    # As in a new process: nothing is known of the conversation here.
    storage_module._orders.clear()
    later = ConversationStorage(tmp, log=null_out())

    def read_to_its_end(path):
      raise AssertionError("the lease read the transcript the load reads next")

    with _patched(storage_module, "_is_damaged", read_to_its_end):
      status, lease = later.acquire_lease(cid)
      assert status == LOCK_ACQUIRED and lease.behind is True
      loaded = later.load(cid)
      assert lease.behind is False
    loaded.meta.title = "renamed"
    assert later.save(loaded, lease=lease) is True
    later.release_lease(lease)
    # The other order: a switch loads first, and takes the lease of what it
    # has loaded.
    storage_module._orders.clear()
    loaded = later.load(cid)
    _status, lease = later.acquire_lease(cid)
    assert lease.behind is False
    assert later.save(loaded, lease=lease) is True
    assert _texts(later.load(cid)) == ["one", "THEIRS"]


def exercise_nothing_is_behind_when_nobody_else_wrote():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    cid = conv.meta.id
    _status, lease = storage.first_save(conv)
    assert lease.behind is False

    def still_ours(what):
      storage.clear_conversation_lock(cid)
      assert storage.defend_lease(lease) == LOCK_ACQUIRED, what
      assert lease.behind is False, what
      assert storage.save(conv, lease=lease) is True, what

    still_ours("unlocked, and nobody came")
    # Another storage object of this process saved.
    second = ConversationStorage(tmp, log=null_out())
    assert second.save(conv, lease=lease) is True
    still_ours("saved through another object")
    # Our own save failed, before its first file and between the two.
    real = storage_module._atomic_replace
    for name in ("messages.json", "meta.json"):

      def failing(tmp_path, path):
        if Path(str(path)).name == name:
          raise OSError("injected")
        return real(tmp_path, path)

      with _patched(storage_module, "_atomic_replace", failing):
        try:
          storage.save(conv, lease=lease)
        except OSError as e:
          assert "injected" in str(e), e
        else:
          raise AssertionError("the save did not fail")
      still_ours("our save failed at %s" % name)
    # Given back and taken again.
    storage.release_lease(lease)
    _status, lease = second.acquire_lease(cid)
    assert lease.behind is False
    assert second.save(conv, lease=lease) is True
    second.release_lease(lease)
    # Presented by mistake with a save of something else, which nobody holds.
    _status, lease = second.acquire_lease(cid)
    assert storage.save(_conv("x"), lease=lease) is False
    assert lease.behind is False
    second.release_lease(lease)
    # Without a marker, with and without a poll.
    lease = _without_a_marker(storage, cid)
    assert lease.behind is False
    assert storage.save(conv, lease=lease) is True
    still_ours("no marker so far")


def exercise_a_poll_during_our_own_save_does_not_put_us_behind():
  """The poll compares the number on disk with what this process has saved.
  A save of ours that has replaced a file, and has not said so yet, is no
  other process's."""
  for replaced in ("messages.json", "meta.json"):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      inside = threading.Event()
      go_on = threading.Event()
      real = storage_module._atomic_replace

      def held(tmp_path, path):
        real(tmp_path, path)
        if threading.current_thread().name == "worker" \
           and Path(str(path)).name == replaced:
          inside.set()
          assert go_on.wait(60)

      conv.append(_text("assistant", "two"))
      results = []
      with _patched(storage_module, "_atomic_replace", held):
        worker = threading.Thread(
          name="worker", daemon=True,
          target=lambda: results.append(
            storage.save_snapshot(conv, reindex=False, lease=lease)))
        worker.start()
        try:
          assert inside.wait(10)
          storage.clear_conversation_lock(cid)
          assert storage.defend_lease(lease) == LOCK_ACQUIRED
          assert lease.behind is False, replaced
        finally:
          go_on.set()
          worker.join(10)
      assert results == [SAVE_WRITTEN], results
      assert storage.save(conv, lease=lease) is True


def exercise_a_poll_that_reads_just_before_our_replace_is_not_misled():
  """The poll reads the files while a save of ours is about to replace them,
  and decides when that is done. The number it has read was ours too. So is a
  directory with nothing in it, which a save of ours is about to fill."""
  for deleted in (False, True):
    with _project() as (tmp, storage, _log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      before = threading.Event()
      go_on = threading.Event()
      real_replace = storage_module._atomic_replace
      real_read = storage_module._read_json

      def held(tmp_path, path):
        if threading.current_thread().name == "worker" and not go_on.is_set():
          before.set()
          assert go_on.wait(60)
        real_replace(tmp_path, path)

      worker = threading.Thread(
        name="worker", daemon=True,
        target=lambda: storage.save_snapshot(
          conv, reindex=False, lease=lease))

      def read_then_let_go(path, *args, **kwargs):
        doc = real_read(path, *args, **kwargs)
        if Path(str(path)).name == "messages.json" and not go_on.is_set():
          go_on.set()
          worker.join(10)
          assert not worker.is_alive()
        return doc

      with _patched(storage_module, "_atomic_replace", held):
        worker.start()
        try:
          assert before.wait(10)
          storage.clear_conversation_lock(cid)
          if deleted:
            for name in ("messages.json", "meta.json"):
              (storage.conv_dir(cid) / name).unlink()
            assert storage.defend_lease(lease) == LOCK_ACQUIRED
          else:
            with _patched(storage_module, "_read_json", read_then_let_go):
              assert storage.defend_lease(lease) == LOCK_ACQUIRED
            assert go_on.is_set()
          assert lease.behind is False, deleted
        finally:
          go_on.set()
          worker.join(10)
      assert storage.save(conv, lease=lease) is True


def exercise_a_refused_save_says_why():
  """The log is where a refused autosave shows, and a turn whose commit was
  refused passes the reason on to the user. Each reason has its own words in
  both, and what the user reads says nothing that a program should do. What a
  program can do is told apart by ``passing``: a refusal for a file that cannot
  be read can be over the next moment, and no other can."""
  # The words of the log, and those for the user. A save that others overtook
  # is no news for the log.
  reasons = {
    "no lease": ("presented no lease", ["does not hold the conversation"]),
    "revoked": ("no longer the conversation's",
                ["no longer holds the conversation"]),
    "held": ("another live process holds", ["is open in another"]),
    "saved and held": ("another live process holds",
                       ["since it was opened here", "still has it open"]),
    "unreadable": ("marker cannot be read", ["lock file"]),
    "files": ("files cannot be read", ["files cannot be read"]),
    "behind": ("loaded again", ["since it was opened here"]),
    "a newer save failed": (None, ["newer save"]),
    "a later end": (None, ["ended after this one"])}
  user_words = set(sum((told for _logged, told in reasons.values()), []))
  log_words = set(logged for logged, _told in reasons.values() if logged)
  for case, (logged, told) in reasons.items():
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      cid = conv.meta.id
      _status, lease = storage.first_save(conv)
      conv.append(_text("assistant", "two"))
      turn = _turn(storage, None if case == "no lease" else lease, conv)
      turn.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
      with contextlib.ExitStack() as during:
        if case == "revoked":
          storage.release_lease(lease)
        elif case == "unreadable":
          during.enter_context(_patched(
            storage_module, "_marker_state",
            lambda p: storage_module._MARKER_UNREADABLE))
        elif case == "files":
          during.enter_context(_unreadable("messages.json", "meta.json"))
        elif case in ("behind", "saved and held"):
          storage.clear_conversation_lock(cid)
          save_in_another_process(tmp, cid)
          storage.defend_lease(lease)
        elif case == "a newer save failed":
          def failing(tmp_path, path):
            raise OSError("injected")
          with _patched(storage_module, "_atomic_replace", failing):
            try:
              storage.save(conv, lease=lease)
            except OSError as e:
              assert "injected" in str(e), e
            else:
              raise AssertionError("the save did not fail")
        elif case == "a later end":
          storage.close_snapshot(cid, lease)
        if "held" in case:
          during.enter_context(held_by_another_process(storage, cid))
        log.truncate(0)
        assert turn.settle() == FAILED, (case, turn.settle_result)
        status = storage.save_snapshot(
          conv, snapshot=turn._frozen_number, lease=turn.lease)
      # Other code compares the status with the constant.
      assert status == SAVE_REFUSED and status != SAVE_WRITTEN, (case, status)
      assert status.passing is (case in ("unreadable", "files")), (
        case, status.passing)
      said = turn.settle_error
      assert status.reason == said, (case, status.reason, said)
      found = sorted(words for words in user_words if words in said)
      assert found == told, (case, said, found)
      for order in ("reload", "has to be", "nothing was written"):
        assert order not in said, (case, said)
      said = log.getvalue()
      assert ("nothing was written" in said) == (logged is not None), (
        case, said)
      assert [words for words in log_words if words in said] == (
        [logged] if logged else []), (case, said)


def exercise_first_save_takes_the_lease_then_saves():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    status, lease = storage.first_save(conv)
    assert status == LOCK_ACQUIRED and lease is not None and lease.has_marker
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    index = (tmp / ".phenix_agent" / "index.json").read_text()
    assert conv.meta.id in index, "listed at once"
    assert storage.save(conv, lease=lease) is True


def exercise_first_save_of_a_held_conversation_saves_nothing():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    other = ConversationStorage(tmp, log=null_out())
    _status, held = other.acquire_lease(conv.meta.id)
    assert storage.first_save(conv) == (LOCK_HELD, None)
    assert not (storage.conv_dir(conv.meta.id) / "messages.json").exists()
    assert not held.revoked and _marker(storage, conv.meta.id).exists()


def exercise_a_failed_first_save_gives_the_lease_back():
  with _project() as (tmp, storage, _log):
    conv = _conv("one")

    def failing(tmp_path, path):
      raise OSError("injected")

    with _patched(storage_module, "_atomic_replace", failing):
      try:
        storage.first_save(conv)
      except OSError as e:
        assert "injected" in str(e)
      else:
        raise AssertionError("the failure was swallowed")
    assert not _marker(storage, conv.meta.id).exists(), "the marker it made"
    status, lease = storage.acquire_lease(conv.meta.id)
    assert status == LOCK_ACQUIRED and lease is not None, "no lease is live"


def exercise_a_first_save_that_is_refused_says_why():
  """Whoever makes a conversation reports what ``first_save`` raises: the
  window after "Save failed: ", a headless run in its last line. So it is the
  reason, and nothing about the id, which says nothing to a user."""
  for fault, words in (("files", "the conversation's files cannot be read"),
                       ("marker", "lock file (.open) cannot be read")):
    with _project() as (tmp, storage, log):
      conv = _conv("one")
      real_state = storage_module._marker_state
      entry = storage_module._order_for(storage._order_key(conv.meta.id))

      def marker_state(path):
        # Only when the save looks at it, under its write lock.
        if entry.write_lock.locked():
          return storage_module._MARKER_UNREADABLE
        return real_state(path)

      with _unreadable("messages.json", "meta.json") if fault == "files" \
           else _patched(storage_module, "_marker_state", marker_state):
        try:
          storage.first_save(conv)
        except OSError as e:
          said = str(e)
        else:
          raise AssertionError(("the save was not refused", fault))
      assert words in said, (fault, said)
      assert conv.meta.id not in said and not said.endswith("."), said
      assert "nothing was written" in log.getvalue(), log.getvalue()
      # The lease was given back, and its marker with it.
      assert not _marker(storage, conv.meta.id).exists(), fault
      status, lease = storage.first_save(conv)
      assert status == LOCK_ACQUIRED and lease.has_marker, fault


def exercise_first_save_in_a_directory_that_cannot_be_written():
  if os.name != "posix" or os.getuid() == 0:
    print("Skipped: exercise_first_save_in_a_directory_that_cannot_be_written: "
          "needs POSIX permissions and a user other than root")
    return
  with _project() as (tmp, storage, _log):
    conv = _conv("one")
    os.chmod(tmp, 0o500)
    try:
      status, lease = storage.first_save(conv)   # the program still starts
      assert status == LOCK_ACQUIRED and lease is not None
      assert lease.unwritable and not lease.has_marker
      assert not (tmp / ".phenix_agent").exists()
    finally:
      os.chmod(tmp, 0o700)


def exercise_a_conversation_is_held_only_through_a_lease():
  """No call takes or releases a conversation by its id: whoever holds one
  has the lease in hand, and gives back that lease."""
  with _project() as (_tmp, storage, _log):
    for name in ("acquire_conversation_lock", "release_conversation_lock"):
      assert not hasattr(storage, name), name


def exercise_the_test_helper_holds_a_conversation_as_its_owner():
  """``hold_conversation`` gives a test what the program has when it saves:
  the live lease, which a session hands to each of its turns."""
  from qttbx.widgets.chat.agent.session import AgentSession
  from qttbx.widgets.chat.agent.tools import ToolPolicy, ToolRegistry
  tmp = Path(tempfile.mkdtemp())
  try:
    conv = _conv("one")
    storage, lease = hold_conversation(conv, project_dir=tmp)
    assert lease.conv_id == conv.meta.id
    assert lease.has_marker and not lease.revoked
    assert storage.acquire_lease(conv.meta.id) == (LOCK_HELD, None)
    assert storage.save(conv, lease=lease) is True
    # A second conversation of the same project.
    second = _conv("two")
    same, second_lease = hold_conversation(second, storage=storage)
    assert same is storage and second_lease.conv_id == second.meta.id
    # A session.
    third = _conv("three")
    session = AgentSession(
      agent=SimpleNamespace(model="m"), conversation=third, storage=storage,
      tools=ToolRegistry(log=null_out()), policy=ToolPolicy(default="allow"),
      profile=None, log=null_out())
    same, third_lease = hold_conversation(session=session)
    assert same is storage and third_lease.conv_id == third.meta.id
    assert session.new_turn().lease is third_lease
    # A conversation somebody holds cannot be taken a second time.
    try:
      hold_conversation(conv, storage=storage)
    except AssertionError as e:
      assert LOCK_HELD in str(e), e
    else:
      raise RuntimeError("one conversation was given two owners")
  finally:
    shutil.rmtree(tmp)


def exercise_the_test_helper_leaves_a_saved_conversation_to_nobody():
  """``save_and_release`` puts a conversation on disk as an earlier run of
  the program leaves it. A save that fails leaves nobody holding it either."""
  with _project() as (_tmp, storage, _log):
    conv = _conv("one")
    save_and_release(storage, conv)
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    assert [m.id for m in storage.list_conversations()] == [conv.meta.id]
    assert not _marker(storage, conv.meta.id).exists()
    unlisted = _conv("two")
    save_and_release(storage, unlisted, reindex=False)
    index = (storage.root / "index.json").read_text()
    assert conv.meta.id in index and unlisted.meta.id not in index

    def failing(tmp_path, path):
      raise OSError("injected")

    conv.append(_text("assistant", "two"))
    with _patched(storage_module, "_atomic_replace", failing):
      try:
        save_and_release(storage, conv)
      except OSError as e:
        assert "injected" in str(e)
      else:
        raise AssertionError("the failure was swallowed")
    with _patched(ConversationStorage, "save_snapshot",
                  lambda self, conv, **kwargs: SAVE_REFUSED):
      try:
        save_and_release(storage, conv)
      except AssertionError as e:
        assert "refused" in str(e), e
      else:
        raise RuntimeError("a refused save went unnoticed")
    assert storage.acquire_lease(conv.meta.id)[0] == LOCK_ACQUIRED


def exercise():
  exercise_a_lease_comes_with_the_marker()
  exercise_one_owner_in_a_process()
  exercise_two_spellings_of_one_project_have_one_owner()
  exercise_nobody_is_let_in_while_a_lease_is_being_taken()
  exercise_a_release_with_an_older_lease_does_nothing()
  exercise_our_own_marker_with_no_live_lease_is_taken_again()
  exercise_a_conversation_held_elsewhere_gives_no_lease()
  exercise_a_directory_that_cannot_be_written_gives_a_lease_and_no_marker()
  exercise_a_transient_failure_gives_a_lease_with_the_warning_status()
  exercise_every_write_presents_its_lease()
  exercise_storage_always_enforces_the_lease()
  exercise_a_lease_is_checked_against_the_marker_at_the_replace()
  exercise_a_lease_without_a_marker_is_checked_against_the_one_on_disk()
  exercise_a_lease_without_a_marker_is_refused_by_an_unreadable_one()
  exercise_a_lease_from_an_unwritable_directory_is_checked_as_well()
  exercise_a_revoked_lease_takes_its_numbers_with_it()
  exercise_two_owners_in_one_process_and_one_outside()
  exercise_a_holder_defends_its_lease()
  exercise_a_lease_without_a_marker_gains_one_when_defended()
  exercise_a_lease_without_a_marker_gains_one_at_its_next_save()
  exercise_a_directory_that_can_be_written_again_is_saved_to()
  exercise_a_project_that_gets_its_permission_back_is_saved_to()
  exercise_a_directory_that_stays_unwritable_is_tried_quietly()
  exercise_a_retry_does_not_write_over_another_process()
  exercise_a_lease_that_is_behind_gets_no_marker()
  exercise_no_marker_is_published_while_the_files_cannot_be_read()
  exercise_an_unwritable_directory_that_another_host_holds()
  exercise_a_passing_fault_does_not_show_that_a_directory_can_be_written()
  exercise_a_lease_that_could_save_goes_on_saying_that_it_cannot()
  exercise_whether_a_lease_can_be_written_now()
  exercise_a_directory_that_a_save_opens_again_can_be_written()
  exercise_a_look_leaves_the_modes_of_the_directories_alone()
  exercise_a_directory_where_only_the_marker_is_denied_is_saved_to()
  exercise_a_look_at_the_marker_does_not_bring_a_directory_back()
  exercise_a_directory_that_cannot_be_looked_at_is_not_a_deleted_one()
  exercise_a_poll_makes_the_directory_that_a_lease_never_had()
  exercise_a_release_during_an_attempt_at_the_marker_leaves_none()
  exercise_a_release_just_before_an_attempt_at_the_marker_prevents_it()
  exercise_a_marker_of_ours_that_was_left_behind_gets_its_owner()
  exercise_a_release_waits_for_the_last_of_two_to_remove_the_marker()
  exercise_a_release_with_no_marker_waits_for_the_save_in_its_replace()
  exercise_a_conversation_saved_elsewhere_is_loaded_before_it_is_saved()
  exercise_a_lease_says_that_it_is_behind()
  exercise_a_poll_that_cannot_write_the_marker_still_says_it_is_behind()
  exercise_a_load_begun_before_the_lease_does_not_clear_it()
  exercise_a_save_that_raised_and_is_on_disk_all_the_same_is_ours()
  exercise_what_is_ours_and_what_is_not_after_a_save_that_raised()
  exercise_each_save_that_raised_can_be_the_one_on_disk()
  exercise_a_poll_beside_a_save_that_raises_and_is_on_disk()
  exercise_a_poll_that_read_before_a_save_that_raised_is_not_misled()
  exercise_a_save_that_raised_is_not_ours_once_the_conversation_is_loaded()
  exercise_a_poll_and_a_load_that_cross_each_other()
  exercise_a_load_beside_the_holder_does_not_disown_its_saves()
  exercise_only_the_last_saves_that_raised_are_remembered()
  exercise_two_transcripts_with_one_number_are_told_apart()
  exercise_a_transcript_with_no_token_is_known_by_its_number()
  exercise_the_marker_stays_while_a_save_of_ours_is_inside_its_replace()
  exercise_the_marker_is_put_back_while_a_save_of_ours_is_inside_its_replace()
  exercise_a_save_of_ours_that_lands_ends_being_behind()
  exercise_a_poll_that_decides_when_a_save_of_ours_is_over()
  exercise_a_save_that_finds_itself_behind_settles_the_marker()
  exercise_a_save_that_finds_itself_behind_gives_the_marker_back()
  exercise_files_that_are_json_and_no_documents_raise_nothing()
  exercise_a_marker_whose_second_look_failed_is_settled_at_the_next_call()
  exercise_a_marker_that_could_not_be_taken_back_goes_later()
  exercise_two_that_take_one_marker_back_leave_that_of_the_next_owner()
  exercise_a_marker_is_removed_when_the_write_lock_was_given_back()
  exercise_nobody_is_let_in_before_the_marker_is_gone()
  exercise_a_save_between_the_marker_and_the_comparison_is_refused()
  exercise_a_conversation_taken_during_the_comparison_is_left_alone()
  exercise_one_load_is_enough_in_every_state()
  exercise_files_that_cannot_be_read_say_nothing_about_who_saved()
  exercise_a_comparison_that_failed_is_made_at_the_next_call()
  exercise_a_damaged_transcript_is_written_over()
  exercise_a_save_goes_by_its_own_comparison()
  exercise_a_save_that_waited_compares_when_its_turn_comes()
  exercise_a_save_and_a_load_wait_for_a_file_that_is_in_use()
  exercise_our_own_save_is_not_taken_for_another_process_s()
  exercise_a_lease_taken_before_the_load_saves_after_it()
  exercise_nothing_is_behind_when_nobody_else_wrote()
  exercise_a_poll_during_our_own_save_does_not_put_us_behind()
  exercise_a_poll_that_reads_just_before_our_replace_is_not_misled()
  exercise_a_refused_save_says_why()
  exercise_first_save_takes_the_lease_then_saves()
  exercise_first_save_of_a_held_conversation_saves_nothing()
  exercise_a_failed_first_save_gives_the_lease_back()
  exercise_a_first_save_that_is_refused_says_why()
  exercise_first_save_in_a_directory_that_cannot_be_written()
  exercise_a_conversation_is_held_only_through_a_lease()
  exercise_the_test_helper_holds_a_conversation_as_its_owner()
  exercise_the_test_helper_leaves_a_saved_conversation_to_nobody()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

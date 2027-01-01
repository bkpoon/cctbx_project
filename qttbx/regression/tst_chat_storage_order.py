"""Snapshot order and the consistent pair of files in ``ConversationStorage``.

A save is a snapshot of the whole conversation. Each carries a number, and a
save below the last one published, or below the floor a closed turn raised,
is refused at its replace. The messages file is replaced first and carries
the number and a copy of the metadata, so that every interruption of a save
leaves something that can be read.
"""

import contextlib
import errno
import io
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path

from libtbx.utils import format_cpu_times, null_out
from qttbx.regression.chat_test_support import (
  held_by_another_process, hold_conversation, save_and_release,
  save_in_another_process)
from qttbx.widgets.chat.agent.conversation import (
  ContentBlock, Conversation, Message, SubagentRecord, TokenUsage, now)
from qttbx.widgets.chat.agent import storage as storage_module
from qttbx.widgets.chat.agent.storage import (
  ConversationStorage, LOCK_ACQUIRED, SAVE_REFUSED, SAVE_SUPERSEDED,
  SAVE_WRITTEN)
from qttbx.widgets.chat.agent.turn import (
  FAILED, KIND_FINISHED, Turn, TurnOutcome)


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
  try:
    yield Path(tmp), ConversationStorage(Path(tmp), log=null_out())
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _patched(name, replacement):
  original = getattr(storage_module, name)
  setattr(storage_module, name, replacement)
  try:
    yield original
  finally:
    setattr(storage_module, name, original)


def _conv_dir(tmp, conv):
  return tmp / ".phenix_agent" / "conversations" / conv.meta.id


def _doc(tmp, conv, name):
  with open(_conv_dir(tmp, conv) / name, encoding="utf-8") as fh:
    return json.load(fh)


def _leftovers(tmp):
  return sorted(str(p) for p in tmp.rglob("*.tmp"))


def exercise_a_save_writes_a_numbered_pair():
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    assert storage.save(conv, lease=lease) is True
    messages = _doc(tmp, conv, "messages.json")
    meta = _doc(tmp, conv, "meta.json")
    assert messages["snapshot"] == meta["snapshot"] == 1, (messages, meta)
    assert messages["meta"]["id"] == conv.meta.id
    assert messages["meta"]["title"] == "t"
    conv.append(_text("assistant", "two"))
    conv.meta.title = "renamed"
    assert storage.save_snapshot(conv, lease=lease) == SAVE_WRITTEN
    messages = _doc(tmp, conv, "messages.json")
    meta = _doc(tmp, conv, "meta.json")
    assert messages["snapshot"] == meta["snapshot"] == 2
    assert messages["meta"]["title"] == meta["title"] == "renamed"
    # Beside the number each save has a token of its own, the same in both
    # files, and also when a number is used a second time.
    tokens = [messages["snapshot_token"]]
    assert isinstance(tokens[0], str) and len(tokens[0]) >= 32, tokens
    assert meta["snapshot_token"] == messages["meta"]["snapshot_token"] \
      == tokens[0]
    number = storage.issue_snapshot(conv.meta.id)
    for _ in range(2):
      assert storage.save_snapshot(
        conv, snapshot=number, lease=lease) == SAVE_WRITTEN
      assert _doc(tmp, conv, "messages.json")["snapshot"] == 3
      tokens.append(_doc(tmp, conv, "messages.json")["snapshot_token"])
      assert _doc(tmp, conv, "meta.json")["snapshot_token"] == tokens[-1]
    assert len(set(tokens)) == 3, tokens
    index = (tmp / ".phenix_agent" / "index.json").read_text(encoding="utf-8")
    assert "token" not in index, "it is no part of what a listing shows"
    loaded = storage.load(conv.meta.id)
    assert _texts(loaded) == ["one", "two"] and loaded.meta.title == "renamed"
    assert _leftovers(tmp) == []


def exercise_an_older_snapshot_is_refused_at_the_replace():
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    older = storage.issue_snapshot(conv.meta.id)
    newer = storage.issue_snapshot(conv.meta.id)
    assert newer > older
    stale = Conversation(meta=conv.meta, messages=list(conv.messages))
    conv.append(_text("assistant", "two"))
    assert storage.save_snapshot(
      conv, snapshot=newer, lease=lease) == SAVE_WRITTEN
    assert storage.save_snapshot(
      stale, snapshot=older, lease=lease) == SAVE_SUPERSEDED
    assert _texts(storage.load(conv.meta.id)) == ["one", "two"]
    assert _leftovers(tmp) == [], "a refused save leaves its temporary files"
    # The same number again is not older.
    assert storage.save_snapshot(
      conv, snapshot=newer, lease=lease) == SAVE_WRITTEN
    # A save with no number is the driver's: numbered as it is called.
    assert storage.save(stale, lease=lease) is True
    assert _texts(storage.load(conv.meta.id)) == ["one"]


def exercise_a_close_raises_the_floor():
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    storage.save(conv, lease=lease)
    autosave = storage.issue_snapshot(conv.meta.id)
    frozen = storage.close_snapshot(conv.meta.id, lease)
    assert frozen > autosave
    partial = Conversation(meta=conv.meta,
                           messages=conv.messages + [_text("assistant", "par")])
    final = Conversation(meta=conv.meta,
                         messages=conv.messages + [_text("assistant", "all")])
    # The autosave has not reached its check: refused, also before the final
    # commit is made. Nothing newer is on disk yet, and the result says so.
    assert storage.save_snapshot(
      partial, snapshot=autosave, lease=lease) == SAVE_REFUSED
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    assert storage.save_snapshot(
      final, snapshot=frozen, lease=lease) == SAVE_WRITTEN
    assert storage.save_snapshot(
      partial, snapshot=autosave, lease=lease) == SAVE_SUPERSEDED
    assert _texts(storage.load(conv.meta.id)) == ["one", "all"]
    assert _leftovers(tmp) == []
    # A later turn's saves are above the floor.
    later = storage.issue_snapshot(conv.meta.id)
    assert later > frozen
    assert storage.save_snapshot(
      conv, snapshot=later, lease=lease) == SAVE_WRITTEN


@contextlib.contextmanager
def _paused_autosave(storage, conv, lease):
  """An autosave of ``conv`` with a partial answer, on a thread of its own,
  held when both of its temporary files are written and nothing is checked
  yet. Yields ``resume()``: lets it go on and returns the status it got."""
  number = storage.issue_snapshot(conv.meta.id)
  partial = Conversation(
    meta=conv.meta, messages=conv.messages + [_text("assistant", "par")])
  written = threading.Event()
  go_on = threading.Event()
  real_write = storage_module._write_tmp
  results = []

  def paused_write(path, mode, write_fn):
    tmp_path = real_write(path, mode, write_fn)
    if threading.current_thread().name == "autosave" \
       and Path(path).name == "meta.json":
      written.set()                     # both temporary files exist now
      assert go_on.wait(60)
    return tmp_path

  def resume():
    go_on.set()
    worker.join(10)
    assert not worker.is_alive(), "the autosave did not return"
    (status,) = results
    return status

  with _patched("_write_tmp", paused_write):
    worker = threading.Thread(
      name="autosave", daemon=True,
      target=lambda: results.append(storage.save_snapshot(
        partial, reindex=False, snapshot=number, lease=lease)))
    worker.start()
    try:
      assert written.wait(10)
      yield resume
    finally:
      go_on.set()
      worker.join(10)


def _files(tmp, conv):
  return [(_conv_dir(tmp, conv) / name).read_bytes()
          for name in ("messages.json", "meta.json")]


def exercise_a_paused_autosave_publishes_nothing_once_the_floor_rises():
  """An autosave that has written its temporary files and then stalls is
  refused when it resumes after its turn was closed: whether the turn's final
  commit is still to come, was made, or failed, and also after another
  process has taken the conversation. A newer turn that saved in between
  changes none of that."""
  # What the autosave is told. Superseded only where a newer snapshot did
  # reach the disk and the conversation is still ours.
  points = (("before the final commit", SAVE_REFUSED),
            ("after the final commit", SAVE_SUPERSEDED),
            ("after a failed final commit", SAVE_REFUSED),
            ("after another process took the marker", SAVE_REFUSED))
  for newer_turn in (False, True):
    for point, told in points:
      where = (point, "with a newer turn saved" if newer_turn else "")
      with _project() as (tmp, storage):
        conv = _conv("one")
        _storage, lease = hold_conversation(conv, storage=storage)
        storage.save(conv, lease=lease)
        final = Conversation(
          meta=conv.meta, messages=conv.messages + [_text("assistant", "all")])
        on_disk = ["one"]
        with contextlib.ExitStack() as held:
          resume = held.enter_context(_paused_autosave(storage, conv, lease))
          # The turn is closed.
          frozen = storage.close_snapshot(conv.meta.id, lease)
          if point == "after a failed final commit":
            def failing(tmp_path, path):
              raise OSError("no space")
            with _patched("_atomic_replace", failing):
              try:
                storage.save_snapshot(final, snapshot=frozen, lease=lease)
              except OSError:
                pass
              else:
                raise AssertionError("the commit did not fail")
          elif point != "before the final commit":
            assert storage.save_snapshot(
              final, snapshot=frozen, lease=lease) == SAVE_WRITTEN
            on_disk = ["one", "all"]
          if newer_turn:
            later = Conversation(
              meta=conv.meta,
              messages=final.messages + [_text("user", "next")])
            assert storage.save_snapshot(
              later, snapshot=storage.issue_snapshot(conv.meta.id),
              lease=lease) == SAVE_WRITTEN
            on_disk = ["one", "all", "next"]
            if told == SAVE_REFUSED and "marker" not in point:
              told = SAVE_SUPERSEDED
          if point == "after another process took the marker":
            held.enter_context(held_by_another_process(storage, conv.meta.id))
          before = _files(tmp, conv)
          assert resume() == told, where
          assert _files(tmp, conv) == before, where
        assert _texts(storage.load(conv.meta.id)) == on_disk, where
        assert _leftovers(tmp) == [], where


def exercise_a_paused_autosave_asks_for_the_marker_when_it_resumes():
  """The turn is still open, so the order would let its autosave through. An
  autosave that prepared its files while the marker was ours is refused if
  another process has taken it by the time of the replace."""
  for taken in (False, True):
    with _project() as (tmp, storage):
      conv = _conv("one")
      _storage, lease = hold_conversation(conv, storage=storage)
      storage.save(conv, lease=lease)
      with contextlib.ExitStack() as held:
        resume = held.enter_context(_paused_autosave(storage, conv, lease))
        if taken:
          held.enter_context(held_by_another_process(storage, conv.meta.id))
        before = _files(tmp, conv)
        status = resume()
        if taken:
          assert status == SAVE_REFUSED, status
          assert _files(tmp, conv) == before, \
            "wrote over what another process holds"
        else:
          assert status == SAVE_WRITTEN, status
      assert _texts(storage.load(conv.meta.id)) == (
        ["one"] if taken else ["one", "par"])
      assert _leftovers(tmp) == []


def exercise_the_final_commit_follows_a_save_held_inside_its_replace():
  """A save that is past its check cannot be stopped. Closing the turn does
  not wait for it; the final commit does, and replaces what it wrote."""
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    storage.save(conv, lease=lease)
    autosave = storage.issue_snapshot(conv.meta.id)
    partial = Conversation(
      meta=conv.meta, messages=conv.messages + [_text("assistant", "par")])
    final = Conversation(
      meta=conv.meta, messages=conv.messages + [_text("assistant", "all")])
    inside = threading.Event()
    go_on = threading.Event()
    real_replace = storage_module._atomic_replace

    def held_replace(tmp_path, path):
      if threading.current_thread().name == "autosave" \
         and Path(str(path)).name == "messages.json":
        inside.set()
        assert go_on.wait(10)
      return real_replace(tmp_path, path)

    with _patched("_atomic_replace", held_replace):
      results = []
      worker = threading.Thread(
        name="autosave",
        target=lambda: results.append(
          storage.save_snapshot(
            partial, reindex=False, snapshot=autosave, lease=lease)))
      worker.start()
      assert inside.wait(10)
      # Closing takes no lock a replace is made under: it returns at once.
      closed = []
      closer = threading.Thread(
        target=lambda: closed.append(
          storage.close_snapshot(conv.meta.id, lease)))
      closer.start()
      closer.join(5)
      assert not closer.is_alive() and closed, "the close waited for a replace"
      commit = threading.Thread(
        target=lambda: results.append(
          storage.save_snapshot(final, snapshot=closed[0], lease=lease)))
      commit.start()
      commit.join(0.1)
      assert commit.is_alive(), "the final commit did not wait for the save"
      go_on.set()
      worker.join(10)
      commit.join(10)
    assert results == [SAVE_WRITTEN, SAVE_WRITTEN], results
    assert _texts(storage.load(conv.meta.id)) == ["one", "all"]
    assert _leftovers(tmp) == []


def exercise_two_instances_share_one_order():
  """The order belongs to the conversation, whichever storage object, and
  whichever path to the project, a writer came through."""
  with _project() as (tmp, storage):
    link = tmp.parent / (tmp.name + "-link")
    try:
      os.symlink(str(tmp), str(link))
    except (OSError, NotImplementedError):
      print("Skipped: exercise_two_instances_share_one_order: no symlinks")
      return
    try:
      other = ConversationStorage(link, log=null_out())
      conv = _conv("one")
      # One process, one owner: both present the one lease.
      _storage, lease = hold_conversation(conv, storage=storage)
      first = storage.issue_snapshot(conv.meta.id)
      second = other.issue_snapshot(conv.meta.id)
      assert second == first + 1
      newer = Conversation(meta=conv.meta,
                           messages=conv.messages + [_text("assistant", "two")])
      assert other.save_snapshot(
        newer, snapshot=second, lease=lease) == SAVE_WRITTEN
      assert storage.save_snapshot(
        conv, snapshot=first, lease=lease) == SAVE_SUPERSEDED
      assert _texts(storage.load(conv.meta.id)) == ["one", "two"]
    finally:
      os.unlink(str(link))


def exercise_numbers_on_disk_go_on_from_what_another_process_wrote():
  """A number repeated across processes could pair one writer's messages
  with another's metadata. The first save in a process continues from the
  number on disk."""
  with _project() as (tmp, storage):
    conv = _conv("one")
    conv_dir = _conv_dir(tmp, conv)
    conv_dir.mkdir(parents=True)
    meta = storage_module._meta_to_dict(conv.meta)
    meta["snapshot"] = 41
    with open(conv_dir / "meta.json", "w", encoding="utf-8") as fh:
      json.dump(meta, fh, default=storage_module._json_default)
    with open(conv_dir / "messages.json", "w", encoding="utf-8") as fh:
      json.dump({"schema_version": "1.0", "snapshot": 41, "meta": meta,
                 "messages": []}, fh, default=storage_module._json_default)
    conv = storage.load(conv.meta.id)
    _storage, lease = hold_conversation(conv, storage=storage)
    assert storage.save(conv, lease=lease) is True
    assert _doc(tmp, conv, "messages.json")["snapshot"] == 42
    assert _doc(tmp, conv, "meta.json")["snapshot"] == 42


def exercise_numbers_go_on_from_a_process_that_wrote_in_between():
  """Another process may write the conversation after this one gave it back,
  or after an Unlock took its marker away. The numbers of this process then
  go on from what the other one wrote. If they did not, one of them would be
  the other's last number, and a save interrupted between its two files would
  leave our messages with the other's metadata."""
  for how in ("released", "unlocked"):
    # How often the other one saves. With 1 its number is the one we would
    # give next; with 0 nobody wrote in between.
    for theirs in (0, 1, 2, 5):
      where = (how, theirs)
      with _project() as (tmp, storage):
        conv = _conv("one", title="ours")
        _storage, lease = hold_conversation(conv, storage=storage)
        for _ in range(2):
          assert storage.save(conv, lease=lease) is True
        assert _doc(tmp, conv, "meta.json")["snapshot"] == 2
        if how == "released":
          storage.release_lease(lease)
        else:
          storage.clear_conversation_lock(conv.meta.id)
        if theirs:
          save_in_another_process(tmp, conv.meta.id, times=theirs)
        found = _doc(tmp, conv, "meta.json")["snapshot"]
        assert found == 2 + theirs, (where, found)
        if how == "released":
          _storage, lease = hold_conversation(conv, storage=storage)
        else:
          assert storage.defend_lease(lease) == LOCK_ACQUIRED
        conv = storage.load(conv.meta.id)
        conv.append(_text("assistant", "two"))
        conv.meta.title = "ours again"
        conv.meta.agent_session_id = "our-session"
        real = storage_module._atomic_replace
        with _patched("_atomic_replace", _fail_replace_of("meta.json", real)):
          _save_expecting_failure(storage, conv, lease)
        number = _doc(tmp, conv, "messages.json")["snapshot"]
        assert number == found + 1, (where, number, found)
        loaded = ConversationStorage(tmp, log=null_out()).load(conv.meta.id)
        assert _texts(loaded) == ["one", "two"], where
        assert loaded.meta.title == "ours again", (where, loaded.meta.title)
        assert loaded.meta.agent_session_id == "our-session", where
        assert storage.save(conv, lease=lease) is True
        assert _doc(tmp, conv, "messages.json")["snapshot"] == \
          _doc(tmp, conv, "meta.json")["snapshot"] == found + 2
  # A number that cannot be read when the lease is taken: ours do not start
  # again from one.
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    for _ in range(3):
      assert storage.save(conv, lease=lease) is True
    storage.release_lease(lease)

    def unreadable(path, **kwargs):
      raise OSError("injected")

    with _patched("_read_json", unreadable):
      _storage, lease = hold_conversation(conv, storage=storage)
    assert storage.save(conv, lease=lease) is True
    assert _doc(tmp, conv, "meta.json")["snapshot"] == 4


def exercise_files_written_before_the_pair_still_load():
  with _project() as (tmp, storage):
    conv = _conv("one", "two")
    conv_dir = _conv_dir(tmp, conv)
    conv_dir.mkdir(parents=True)
    with open(conv_dir / "meta.json", "w", encoding="utf-8") as fh:
      json.dump(storage_module._meta_to_dict(conv.meta), fh,
                default=storage_module._json_default)
    with open(conv_dir / "messages.json", "w", encoding="utf-8") as fh:
      json.dump({"schema_version": "1.0",
                 "messages": [storage_module._message_to_dict(m)
                              for m in conv.messages]},
                fh, default=storage_module._json_default)
    loaded = storage.load(conv.meta.id)
    assert _texts(loaded) == ["one", "two"] and loaded.meta.title == "t"
    assert [m.id for m in storage.list_conversations()] == [conv.meta.id]
    loaded.append(_text("user", "three"))
    _storage, lease = hold_conversation(loaded, storage=storage)
    assert storage.save(loaded, lease=lease) is True
    assert _doc(tmp, conv, "messages.json")["snapshot"] == 1
    assert _texts(storage.load(conv.meta.id)) == ["one", "two", "three"]


def _fail_replace_of(name, real_replace):
  def replace(tmp_path, path):
    if Path(str(path)).name == name:
      raise OSError("injected: %s" % name)
    return real_replace(tmp_path, path)
  return replace


def _save_expecting_failure(storage, conv, lease):
  try:
    storage.save(conv, lease=lease)
  except OSError as e:
    assert "injected" in str(e), e
  else:
    raise AssertionError("the save did not fail")


def exercise_a_failed_messages_replace_leaves_the_last_snapshot():
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, lease = hold_conversation(conv, storage=storage)
    storage.save(conv, lease=lease)
    conv.append(_text("assistant", "two"))
    conv.meta.title = "renamed"
    real = storage_module._atomic_replace
    with _patched("_atomic_replace", _fail_replace_of("messages.json", real)):
      _save_expecting_failure(storage, conv, lease)
    for reader in (storage, ConversationStorage(tmp, log=null_out())):
      loaded = reader.load(conv.meta.id)
      assert _texts(loaded) == ["one"] and loaded.meta.title == "t"
      assert [m.title for m in reader.list_conversations()] == ["t"]
    assert _leftovers(tmp) == []
    # The next save persists both.
    assert storage.save(conv, lease=lease) is True
    assert _texts(storage.load(conv.meta.id)) == ["one", "two"]


def _listed(reader, conv):
  """The one row a listing has for ``conv``."""
  (row,) = [m for m in reader.list_conversations() if m.id == conv.meta.id]
  return row


def exercise_metadata_is_rebuilt_when_only_messages_were_replaced():
  """``load`` and the listing go by the same rule: the metadata is the copy in
  the messages. The listing does so from a cached index, which the save that
  was interrupted did not update, and from a scan."""
  with _project() as (tmp, storage):
    other = _conv("x", title="other")
    save_and_release(storage, other)
    conv = _conv("one")
    conv.meta.agent_session_id = "old-session"
    _storage, lease = hold_conversation(conv, storage=storage)
    storage.save(conv, lease=lease)
    conv.append(_text("assistant", "two"))
    conv.meta.title = "renamed"
    conv.meta.agent_session_id = "new-session"
    real = storage_module._atomic_replace
    with _patched("_atomic_replace", _fail_replace_of("meta.json", real)):
      _save_expecting_failure(storage, conv, lease)
    assert _doc(tmp, conv, "meta.json")["title"] == "t", "the older file stays"
    for _ in range(2):                  # reopen once more and get the same
      for reader in (storage, ConversationStorage(tmp, log=null_out())):
        loaded = reader.load(conv.meta.id)
        assert _texts(loaded) == ["one", "two"]
        assert loaded.meta.title == "renamed"
        assert loaded.meta.agent_session_id == "new-session"
    index = tmp / ".phenix_agent" / "index.json"
    assert '"renamed"' not in index.read_text(), "no save updated the index"
    for state in ("the index of the save before", "no index", "a new index"):
      if state == "no index":
        index.unlink()
      for reader in (storage, ConversationStorage(tmp, log=null_out())):
        row = _listed(reader, conv)
        assert row.title == "renamed", (state, row.title)
        assert row.updated_at == conv.meta.updated_at, state
        assert row.updated_at == reader.load(conv.meta.id).meta.updated_at
        assert _listed(reader, other).title == "other", state
    assert _leftovers(tmp) == []


def exercise_the_two_files_are_paired_by_token():
  """Our replace of the messages stalls, and another process takes the
  conversation, saves it under the number we have, and leaves. Then ours goes
  through, and the one of the metadata fails. What is on disk is our
  transcript beside the metadata of the other one, with one number."""
  with _project() as (tmp, storage):
    conv = _conv("one", title="ours")
    conv.meta.agent_session_id = "our-session"
    _storage, lease = hold_conversation(conv, storage=storage)
    assert storage.save(conv, lease=lease) is True
    real = storage_module._atomic_replace

    def replace(tmp_path, path):
      if Path(str(path)).name == "meta.json":
        raise OSError("injected")
      storage.clear_conversation_lock(conv.meta.id)
      save_in_another_process(tmp, conv.meta.id, text="THEIRS")
      return real(tmp_path, path)

    conv.append(_text("assistant", "two"))
    with _patched("_atomic_replace", replace):
      _save_expecting_failure(storage, conv, lease)
    messages, meta = [_doc(tmp, conv, name)
                      for name in ("messages.json", "meta.json")]
    assert messages["snapshot"] == meta["snapshot"], "the case is another one"
    assert (messages["meta"]["title"], meta["title"]) == ("ours", "theirs")
    index = tmp / ".phenix_agent" / "index.json"
    for state in ("the index of the other one", "no index"):
      if state == "no index":
        index.unlink()
      for reader in (storage, ConversationStorage(tmp, log=null_out())):
        loaded = reader.load(conv.meta.id)
        assert _texts(loaded) == ["one", "two"], state
        assert loaded.meta.title == "ours", (state, loaded.meta.title)
        assert loaded.meta.agent_session_id == "our-session", state
        assert _listed(reader, conv).title == "ours", state
  # Where one of the files has no token, the number is what pairs them.
  for of_messages, of_meta, paired in (
      ((3, "a"), (3, "a"), True), ((3, "a"), (3, "b"), False),
      ((3, "a"), (4, "b"), False), ((3, "a"), (4, "a"), True),
      ((3, "a"), (3, None), True),
      ((3, None), (3, "a"), True), ((3, None), (3, None), True),
      ((3, "a"), (4, None), False), ((3, None), (4, "a"), False),
      # What is no token counts as none.
      ((3, "a"), (3, ""), True), ((3, 5), (3, "a"), True),
      ((3, ["a"]), (3, "b"), True)):
    where = (of_messages, of_meta)
    with _project() as (tmp, storage):
      conv = _conv("one", title="the copy")
      save_and_release(storage, conv)
      messages, meta = [_doc(tmp, conv, name)
                        for name in ("messages.json", "meta.json")]
      meta["title"] = "the file"
      for doc, (number, token) in ((messages, of_messages), (meta, of_meta)):
        doc["snapshot"], doc["snapshot_token"] = number, token
        if token is None:
          del doc["snapshot_token"]
      for name, doc in (("messages.json", messages), ("meta.json", meta)):
        (_conv_dir(tmp, conv) / name).write_text(
          json.dumps(doc), encoding="utf-8")
      expected = "the file" if paired else "the copy"
      assert storage.load(conv.meta.id).meta.title == expected, where
      (tmp / ".phenix_agent" / "index.json").unlink()
      assert _listed(storage, conv).title == expected, where


@contextlib.contextmanager
def _in_the_first_read_of(name, act):
  """Call ``act`` once, when ``name`` has been read for the first time and
  before the reader goes on. Yields the list of what was read."""
  real_read = storage_module._read_json
  opened = []

  def read(path, *args, **kwargs):
    doc = real_read(path, *args, **kwargs)
    opened.append(Path(str(path)).name)
    if opened.count(name) == 1 and opened[-1] == name:
      act()
    return doc

  with _patched("_read_json", read):
    yield opened


def exercise_a_save_during_a_load_is_not_paired_with_what_was_read():
  """A load compares two files and returns one snapshot. A whole save that
  lands after it has read either of them changes nothing about that: the
  metadata it returns is the document it compared."""
  for during in ("meta.json", "messages.json"):
    with _project() as (tmp, storage):
      conv = _conv("v0", title="v0")
      conv.meta.agent_session_id = "s0"
      _storage, lease = hold_conversation(conv, storage=storage)
      assert storage.save(conv, lease=lease) is True

      def save_once():
        conv.append(_text("assistant", "v1"))
        conv.meta.title = "v1"
        conv.meta.agent_session_id = "s1"
        assert storage.save(conv, lease=lease, reindex=False) is True

      reader = ConversationStorage(tmp, log=null_out())
      with _in_the_first_read_of(during, save_once):
        loaded = reader.load(conv.meta.id)
      assert (_texts(loaded), loaded.meta.title,
              loaded.meta.agent_session_id) == (["v0"], "v0", "s0"), (
                during, _texts(loaded), loaded.meta.title)
      # A scan goes by one reading of the file as well.
      with _in_the_first_read_of("meta.json", lambda: None) as opened:
        (row,) = reader._scan_conversation_metas()
      assert row.title == "v1"
      assert opened.count("meta.json") == 1, opened


def exercise_unreadable_metadata_is_rebuilt_from_the_copy():
  with _project() as (tmp, storage):
    conv = _conv("one", title="kept")
    _storage, lease = hold_conversation(conv, storage=storage)
    storage.save(conv, lease=lease)
    (_conv_dir(tmp, conv) / "meta.json").write_text("{ not json")
    loaded = storage.load(conv.meta.id)
    assert _texts(loaded) == ["one"] and loaded.meta.title == "kept"
    os.utime(_conv_dir(tmp, conv))      # changed after the index was written
    assert _listed(storage, conv).title == "kept", "the cached row stays"
    # The next save writes a whole pair again.
    assert storage.save(loaded, lease=lease) is True
    assert _doc(tmp, conv, "meta.json")["title"] == "kept"


def exercise_the_head_of_a_transcript_is_read_without_its_messages():
  """A listing reads the number and the metadata copy of every conversation,
  and must not parse the transcripts for that."""
  parse = storage_module._parse_messages_head
  meta = {"title": 'about "messages": [ and \\', "summary": ""}
  messages = [{"role": "user", "content": "x" * 100}] * 5000
  # Wherever the end of a chunk falls, also inside the key it looks for.
  for length in range(8192 - 250, 8192 + 10):
    meta["summary"] = "s" * length
    doc = {"schema_version": "1.0", "snapshot": 7, "meta": meta,
           "messages": messages[:1]}
    head = parse(io.StringIO(json.dumps(doc, indent=2)))
    assert head == {"schema_version": "1.0", "snapshot": 7, "meta": meta}
  meta["summary"] = "short"
  doc["messages"] = messages
  text = io.StringIO(json.dumps(doc, indent=2))
  assert parse(text)["snapshot"] == 7
  assert text.tell() <= 8192, "the transcript was read"
  # Files from before there was a copy.
  assert parse(io.StringIO(json.dumps(
    {"schema_version": "1.0", "messages": messages[:1]}))) == {
      "schema_version": "1.0"}
  # A document in an order that is not ours is understood as well.
  for other in ({"messages": messages, "snapshot": 7, "meta": meta},
                {"extra": {"messages": 1}, "snapshot": 7, "messages": []},
                {"snapshot": 7}):
    assert parse(io.StringIO(json.dumps(other))) == other
  try:
    parse(io.StringIO('{"snapshot": 7, "meta"'))
  except ValueError:
    pass
  else:
    raise AssertionError("a damaged document was read")


class _WindowsOs:
  """The ``os`` module with the name it has on Windows."""

  name = "nt"

  def __getattr__(self, attribute):
    return getattr(os, attribute)


def exercise_a_listing_does_not_wait_for_a_transcript_it_cannot_open():
  """On Windows a file another program keeps open is tried again for two
  seconds. A listing opens every transcript only to compare its number, and
  others wait for it: it tries once, and takes the row from ``meta.json``."""
  with _project() as (tmp, storage):
    convs = [_conv("one", title=title) for title in "abc"]
    for conv in convs:
      save_and_release(storage, conv)
    opened = []
    import builtins

    def closed_to_us(path, *args, **kwargs):
      if Path(str(path)).name == "messages.json":
        opened.append(str(path))
        raise PermissionError(errno.EACCES, "kept open by another program")
      return builtins.open(path, *args, **kwargs)

    def waited(seconds):
      raise AssertionError("a listing waited for a file it cannot open")

    real_sleep = storage_module.time.sleep
    storage_module.open = closed_to_us
    storage_module.time.sleep = waited
    try:
      with _patched("os", _WindowsOs()):
        assert sorted(m.title for m in storage._rebuild_index()) == [
          "a", "b", "c"]
        assert len(opened) == len(set(opened)) == 3, len(opened)
        # A cached listing that looks at them: the same.
        del opened[:]
        for conv in convs:
          os.utime(_conv_dir(tmp, conv))
        assert sorted(m.title for m in storage.list_conversations()) == [
          "a", "b", "c"]
        assert len(opened) == len(set(opened)) == 3, len(opened)
    finally:
      storage_module.time.sleep = real_sleep
      del storage_module.open


def exercise_a_cached_listing_opens_only_what_changed_since():
  """The cached index spares a listing the files of the conversations: only
  those of a directory that changed after the index was written are opened."""
  with _project() as (tmp, storage):
    convs = [_conv("one", title=title) for title in "ab"]
    for conv in convs:
      save_and_release(storage, conv)
    index = tmp / ".phenix_agent" / "index.json"
    written = index.stat().st_mtime_ns
    for conv in convs:
      os.utime(_conv_dir(tmp, conv), ns=(written - 1000, written - 1000))
    opened = []
    real_head = storage_module._messages_head

    def counting(conv_dir, **kwargs):
      opened.append(conv_dir.name)
      return real_head(conv_dir, **kwargs)

    with _patched("_messages_head", counting):
      assert sorted(m.title for m in storage.list_conversations()) == ["a", "b"]
      assert opened == [], "files were opened for a listing that was cached"
      # The same moment counts as after: the clock of a disk can be coarse.
      os.utime(_conv_dir(tmp, convs[0]), ns=(written, written))
      assert sorted(m.title for m in storage.list_conversations()) == ["a", "b"]
      assert opened == [convs[0].meta.id], opened


def exercise_a_first_save_that_leaves_no_metadata_is_still_found():
  with _project() as (tmp, storage):
    old = _conv("old", title="old")
    save_and_release(storage, old)      # a valid cached index exists
    conv = _conv("one", title="new")
    _storage, lease = hold_conversation(conv, storage=storage)
    real = storage_module._atomic_replace
    with _patched("_atomic_replace", _fail_replace_of("meta.json", real)):
      _save_expecting_failure(storage, conv, lease)
    assert not (_conv_dir(tmp, conv) / "meta.json").exists()
    for _ in range(2):
      for reader in (storage, ConversationStorage(tmp, log=null_out())):
        loaded = reader.load(conv.meta.id)
        assert _texts(loaded) == ["one"] and loaded.meta.title == "new"
        assert sorted(m.title for m in reader.list_conversations()) == [
          "new", "old"], [m.title for m in reader.list_conversations()]


def exercise_a_failed_index_update_keeps_the_save_and_repairs_the_listing():
  with _project() as (tmp, storage):
    old = _conv("old", title="old")
    _storage, old_lease = hold_conversation(old, storage=storage)
    storage.save(old, lease=old_lease)
    conv = _conv("one", title="new")
    _storage, lease = hold_conversation(conv, storage=storage)
    real = storage_module._atomic_replace
    with _patched("_atomic_replace", _fail_replace_of("index.json", real)):
      assert storage.save(conv, lease=lease) is True, \
        "the conversation itself was saved"
    assert _texts(storage.load(conv.meta.id)) == ["one"]
    for reader in (storage, ConversationStorage(tmp, log=null_out())):
      assert sorted(m.title for m in reader.list_conversations()) == [
        "new", "old"]
    index = json.load(open(tmp / ".phenix_agent" / "index.json"))
    assert sorted(c["title"] for c in index["conversations"]) == ["new", "old"]
    # A conversation that was already listed: its row is stale after the
    # failed update, and this storage knows it.
    old.meta.title = "old, renamed"
    with _patched("_atomic_replace", _fail_replace_of("index.json", real)):
      assert storage.save(old, lease=old_lease) is True
      # Nor does a listing fail because the index cannot be written.
      assert sorted(m.title for m in storage.list_conversations()) == [
        "new", "old, renamed"]
    assert sorted(m.title for m in storage.list_conversations()) == [
      "new", "old, renamed"]
    index = json.load(open(tmp / ".phenix_agent" / "index.json"))
    assert sorted(c["title"] for c in index["conversations"]) == [
      "new", "old, renamed"]


class _WatchedLock:
  """Takes the place of a chat root's index lock, and can tell a test that a
  thread found it taken."""

  def __init__(self, storage):
    self._lock = threading.RLock()
    self._on_wait = lambda: None
    storage_module._index_locks[storage._real_root()] = self

  def __enter__(self):
    if not self._lock.acquire(blocking=False):
      self._on_wait()
      self._lock.acquire()

  def __exit__(self, *exc_info):
    self._lock.release()

  def run_beside(self, fn):
    """Run ``fn`` on a thread of its own, until it returns or has to wait for
    the lock. Returns the thread, and which of the two it was."""
    outcomes = []
    stopped = threading.Event()

    def stop(outcome):
      outcomes.append(outcome)
      stopped.set()

    def run():
      try:
        fn()
      except Exception as e:
        stop("raised %r" % e)
      else:
        stop("returned")

    self._on_wait = lambda: stop("waits")
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert stopped.wait(10), "neither returned nor waits for the index lock"
    return thread, outcomes


class _Pause:
  """Holds the thread named ``first`` where it calls ``here``."""

  def __init__(self):
    self.reached = threading.Event()
    self.go_on = threading.Event()

  def here(self):
    if threading.current_thread().name == "first":
      self.reached.set()
      assert self.go_on.wait(60)


@contextlib.contextmanager
def _paused_first(patches, fn):
  """Run ``fn`` on the thread ``first`` until it is held in one of the
  ``patches``, each a (owner, name, replacement); let it finish at the end of
  the block or at ``resume()``, which is what this yields."""
  pause = _Pause()
  real = [(owner, name, getattr(owner, name)) for owner, name, _make in patches]
  for (owner, name, make), (_o, _n, original) in zip(patches, real):
    setattr(owner, name, make(pause, original))
  errors = []

  def run():
    try:
      fn()
    except Exception as e:
      errors.append(e)

  first = threading.Thread(name="first", target=run, daemon=True)

  def resume():
    pause.go_on.set()
    first.join(10)
    assert not first.is_alive() and not errors, errors

  try:
    first.start()
    assert pause.reached.wait(10), errors
    yield resume
  finally:
    pause.go_on.set()
    first.join(10)
    for owner, name, original in real:
      setattr(owner, name, original)


def _held_after_the_scan(pause, real_scan):
  def scan(self):
    found = real_scan(self)
    pause.here()
    return found
  return scan


def _held_before_replacing(name):
  def make(pause, real_replace):
    def replace(tmp_path, path):
      if Path(str(path)).name == name:
        pause.here()
      return real_replace(tmp_path, path)
    return replace
  return make


def _held_half_way(pause, real_rmtree):
  """A delete, when the files are gone and the directory is not."""
  def rmtree(path, *args, **kwargs):
    if threading.current_thread().name == "first":
      assert not (Path(path) / "meta.json").exists(), path
      pause.here()
    return real_rmtree(path, *args, **kwargs)
  return rmtree


def exercise_an_older_scan_does_not_bring_back_what_was_deleted():
  """A commit on the worker's thread scans every conversation, then writes
  the index. A conversation deleted, or one renamed, on the GUI's thread
  between the two is not undone by the older scan: the index is brought up to
  date once more, after the worker has written it."""
  for act in ("a delete", "a rename"):
    for same_object in (True, False):
      where = (act, same_object)
      with _project() as (tmp, storage):
        gui = storage if same_object else ConversationStorage(
          tmp, log=null_out())
        kept, other = _conv("one", title="kept"), _conv("one", title="old name")
        _storage, kept_lease = hold_conversation(kept, storage=storage)
        _storage, other_lease = hold_conversation(other, storage=storage)
        assert storage.save(kept, lease=kept_lease) is True
        assert storage.save(other, lease=other_lease) is True

        def user():
          if act == "a delete":
            gui.delete(other.meta.id, lease=other_lease)
          else:
            other.meta.title = "new name"
            assert gui.save(other, lease=other_lease) is True

        lock = _WatchedLock(storage)
        with _paused_first(
            [(ConversationStorage, "_scan_conversation_metas",
              _held_after_the_scan)],
            lambda: storage.save(kept, lease=kept_lease)) as resume:
          acting, _outcomes = lock.run_beside(user)
          if act == "a rename":
            assert _doc(tmp, other, "meta.json")["title"] == "new name", \
              "the rename itself waited for the index"
          resume()
          acting.join(10)
          assert not acting.is_alive()
        expected = ["kept"] if act == "a delete" else ["kept", "new name"]
        for reader in (storage, gui, ConversationStorage(tmp, log=null_out())):
          titles = sorted(m.title for m in reader.list_conversations())
          assert titles == expected, (where, titles)


def _record():
  return SubagentRecord(
    sub_id="sa_1", parent_conversation_id="", parent_tool_use_id="",
    task="a review", profile_name="p", model="m", started_at=now(),
    finished_at=now(), final_text="fine", token_usage=TokenUsage(),
    messages=[])


def exercise_what_waits_for_the_index():
  """In one process, a scan with the write of the index after it, and a
  delete, run one at a time for a chat root, also through another storage
  object. A save and a sub-agent record wait only to bring the index up to
  date, with their own files on disk by then; an autosave, which leaves the
  index alone, does not wait."""
  waits = {"a save": True, "an autosave": False, "a sub-agent record": True,
           "a delete": True, "a rebuilt listing": True}
  for under_way in ("a refresh", "a rebuilt listing", "a delete"):
    for other, has_to_wait in waits.items():
      where = (under_way, other)
      with _project() as (tmp, storage):
        second = ConversationStorage(tmp, log=null_out())
        a, b, c, d = [_conv("one", title=title) for title in "abcd"]
        save_and_release(storage, c)
        save_and_release(storage, d)
        _storage, a_lease = hold_conversation(a, storage=storage)
        _storage, b_lease = hold_conversation(b, storage=storage)
        assert storage.save(a, lease=a_lease) is True
        assert storage.save(b, lease=b_lease) is True
        scan = (ConversationStorage, "_scan_conversation_metas",
                _held_after_the_scan)
        patch, first = {
          "a refresh": (scan, lambda: storage.save(a, lease=a_lease)),
          "a rebuilt listing": (scan, lambda: storage._rebuild_index()),
          "a delete": ((shutil, "rmtree", _held_half_way),
                       lambda: storage.delete(c.meta.id)),
        }[under_way]
        beside = {
          "a save": lambda: second.save(b, lease=b_lease),
          "an autosave": lambda: second.save(b, reindex=False, lease=b_lease),
          "a sub-agent record":
            lambda: second.store_subagent(b.meta.id, _record()),
          "a delete": lambda: second.delete(d.meta.id),
          "a rebuilt listing": lambda: second._rebuild_index(),
        }[other]
        b.meta.title = "b, renamed"
        lock = _WatchedLock(storage)
        with _paused_first([patch], first) as resume:
          thread, outcomes = lock.run_beside(beside)
          assert outcomes == ["waits" if has_to_wait else "returned"], (
            where, outcomes)
          if other in ("a save", "an autosave"):
            assert _doc(tmp, b, "meta.json")["title"] == "b, renamed", where
          elif other == "a sub-agent record":
            assert (_conv_dir(tmp, b) / "subagents" / "sa_1.json").exists()
          resume()
          thread.join(10)
          assert not thread.is_alive(), where
          assert outcomes[-1] == "returned", (where, outcomes)
        fresh = ConversationStorage(tmp, log=null_out())
        listed = sorted(m.id for m in fresh.list_conversations())
        os.unlink(tmp / ".phenix_agent" / "index.json")
        assert listed == sorted(
          m.id for m in fresh.list_conversations()), where


def _within_bounds(what, fn):
  """What ``fn`` returns, called on a thread that is not waited for forever."""
  results = []
  errors = []

  def run():
    try:
      results.append(fn())
    except Exception as e:
      errors.append(e)

  thread = threading.Thread(target=run, daemon=True)
  thread.start()
  thread.join(10)
  assert not thread.is_alive(), "%s was held up" % what
  assert not errors, (what, errors)
  return results[0]


def exercise_a_replace_that_stalls_holds_up_no_other_conversation():
  """A replace that does not return, on a share that went away, keeps back
  the later saves of its own conversation and nothing else in the process:
  another conversation is saved, deleted and listed meanwhile."""
  for stalled_at in ("messages.json", "meta.json"):
    with _project() as (tmp, storage):
      gui = ConversationStorage(tmp, log=null_out())
      index = tmp / ".phenix_agent" / "index.json"
      a, b, c = [_conv("one", title=title) for title in "abc"]
      save_and_release(storage, c)
      _storage, a_lease = hold_conversation(a, storage=storage)
      _storage, b_lease = hold_conversation(b, storage=storage)
      assert storage.save(a, lease=a_lease) is True
      assert storage.save(b, lease=b_lease) is True

      def titles(reader):
        return sorted(
          m.title for m in reader.list_conversations() if not m.readonly)

      a.meta.title = "a, renamed"
      with _paused_first(
          [(storage_module, "_atomic_replace",
            _held_before_replacing(stalled_at))],
          lambda: storage.save(a, lease=a_lease)) as resume:
        # What the listing says of the stalled one is what is on disk of it.
        a_now = "a" if stalled_at == "messages.json" else "a, renamed"
        b.meta.title = "b, renamed"
        assert _within_bounds(
          "a save", lambda: gui.save(b, lease=b_lease)) is True
        assert _within_bounds("an autosave", lambda: gui.save(
          b, lease=b_lease, reindex=False)) is True
        _within_bounds("a sub-agent record", lambda: gui.store_subagent(
          b.meta.id, _record()))
        assert _within_bounds("a listing", lambda: titles(gui)) == [
          a_now, "b, renamed", "c"], stalled_at
        _within_bounds("a delete", lambda: gui.delete(c.meta.id))
        index.unlink()
        assert _within_bounds("a rebuilt listing", lambda: titles(gui)) == [
          a_now, "b, renamed"], stalled_at
        assert index.exists()
        resume()
      # The save that was held brings the index up to date when it returns.
      for reader in (storage, gui, ConversationStorage(tmp, log=null_out())):
        assert titles(reader) == ["a, renamed", "b, renamed"], stalled_at


def exercise_a_directory_that_holds_no_conversation_does_not_force_a_rescan():
  """A directory that can never be listed (a marker and nothing else) is
  remembered by the index, so the cached listing stays in use."""
  with _project() as (tmp, storage):
    conv = _conv("one")
    save_and_release(storage, conv)
    (tmp / ".phenix_agent" / "conversations" / "c_empty").mkdir()
    assert [m.id for m in storage.list_conversations()] == [conv.meta.id]
    scans = []
    real_scan = ConversationStorage._scan_conversation_metas

    def counting(self):
      scans.append(1)
      return real_scan(self)

    ConversationStorage._scan_conversation_metas = counting
    try:
      fresh = ConversationStorage(tmp, log=null_out())
      assert [m.id for m in fresh.list_conversations()] == [conv.meta.id]
      assert [m.id for m in fresh.list_conversations()] == [conv.meta.id]
    finally:
      ConversationStorage._scan_conversation_metas = real_scan
    assert scans == [], "the cached index was not used"


def exercise_a_row_with_an_unsafe_id_does_not_force_a_rescan():
  """A conversation that was shared, or edited by hand, can carry an id that
  is no name of a directory. Its row is listed as it is cached, as that of a
  directory that is gone would be; the index stays in use for all of them."""
  with _project() as (tmp, storage):
    conv = _conv("one", title="ours")
    save_and_release(storage, conv)
    scans = []
    real_scan = ConversationStorage._scan_conversation_metas

    def counting(self):
      scans.append(1)
      return real_scan(self)

    ConversationStorage._scan_conversation_metas = counting
    try:
      for i, unsafe in enumerate(
          ("a/b", "..", "", "c:d", "nul\x00", "half a pair \ud800")):
        meta = storage_module._meta_to_dict(conv.meta)
        meta.update(id=unsafe, title="shared %d" % i)
        shared = tmp / ".phenix_agent" / "conversations" / ("shared%d" % i)
        shared.mkdir()
        with open(shared / "meta.json", "w", encoding="utf-8") as fh:
          json.dump(meta, fh, default=storage_module._json_default)
        expected = ["ours"] + ["shared %d" % k for k in range(i + 1)]
        del scans[:]
        for reader in (storage, storage,
                       ConversationStorage(tmp, log=null_out())):
          titles = sorted(m.title for m in reader.list_conversations())
          assert titles == expected, (ascii(unsafe), titles)
        assert len(scans) <= 1, (ascii(unsafe), "scans: %d" % len(scans))
      # A row that did change is still looked at beside them.
      _storage, lease = hold_conversation(conv, storage=storage)
      conv.meta.title = "renamed"
      real = storage_module._atomic_replace
      with _patched("_atomic_replace", _fail_replace_of("meta.json", real)):
        _save_expecting_failure(storage, conv, lease)
      del scans[:]
      assert _listed(storage, conv).title == "renamed" and scans == [], scans
    finally:
      ConversationStorage._scan_conversation_metas = real_scan


def exercise_a_number_that_is_no_integer_counts_as_none():
  """The number in a file that was damaged or edited by hand can be anything
  JSON has; one such as 1e999 is read as infinity. ``load`` opens the
  conversation all the same, and a save goes on from there."""
  infinity = json.loads("1e999")
  for number in (infinity, -infinity, float("nan"), 2.5, True, "7", [3], None):
    with _project() as (tmp, storage):
      conv = _conv("one")
      _storage, lease = hold_conversation(conv, storage=storage)
      assert storage.save(conv, lease=lease) is True
      doc = _doc(tmp, conv, "messages.json")
      doc["snapshot"] = number
      (_conv_dir(tmp, conv) / "messages.json").write_text(
        json.dumps(doc), encoding="utf-8")
      assert storage_module._number_of(
        _doc(tmp, conv, "messages.json")) == 0, number
      loaded = storage.load(conv.meta.id)
      assert _texts(loaded) == ["one"], number
      assert [m.id for m in storage.list_conversations()] == [conv.meta.id]
      assert storage.save(loaded, lease=lease) is True, number
      assert _doc(tmp, conv, "messages.json")["snapshot"] == \
        _doc(tmp, conv, "meta.json")["snapshot"] == 2, number
  for doc, number in (({"snapshot": 3}, 3), ({"snapshot": 3.0}, 3),
                      ({}, 0), (None, 0), ([1], 0)):
    assert storage_module._number_of(doc) == number, doc


def exercise_closing_before_any_save_reserves_no_number():
  """``close_snapshot`` must not touch the filesystem. For a conversation
  this storage has not yet resolved it reserves nothing, and the commit that
  follows is numbered when it is made."""
  with _project() as (tmp, storage):
    conv = _conv("one")
    _another, lease = hold_conversation(conv, project_dir=tmp)
    with _patched("_known_root", None):
      assert storage.close_snapshot(conv.meta.id, lease) is None
    assert storage.save_snapshot(
      conv, snapshot=None, lease=lease) == SAVE_WRITTEN
    assert storage.close_snapshot(conv.meta.id, lease) is not None


def exercise_a_late_close_does_not_raise_the_floor_of_the_next_owner():
  """A turn that was left behind closes when its conversation has gone to the
  next owner in this process, whose save has its number by then. The floor is
  that owner's: the save is written. What the turn commits is refused, as it
  was for its lease."""
  with _project() as (tmp, storage):
    conv = _conv("one")
    _storage, first = hold_conversation(conv, storage=storage)
    assert storage.save(conv, lease=first) is True
    late = Turn(conv.meta.id)
    late.bind(conversation=Conversation(
      meta=conv.meta, messages=conv.messages + [_text("assistant", "late")]),
      storage=storage, lease=first)
    storage.release_lease(first)
    _storage, second = hold_conversation(conv, storage=storage)
    number = storage.issue_snapshot(conv.meta.id)
    late.close(TurnOutcome(kind=KIND_FINISHED, finish="clean"))
    conv.append(_text("assistant", "two"))
    saved = storage.save_snapshot(conv, snapshot=number, lease=second)
    assert saved == SAVE_WRITTEN, (
      "the next owner's save was refused", getattr(saved, "reason", saved))
    assert late.settle() == FAILED
    assert "no longer holds" in late.settle_error, late.settle_error
    assert _texts(storage.load(conv.meta.id)) == ["one", "two"]
    # Nothing is reserved either for who has no lease at all. The holder's
    # close takes the next number.
    for lease in (first, None):
      assert storage.close_snapshot(conv.meta.id, lease) is None
    assert storage.close_snapshot(conv.meta.id, second) == number + 1


def exercise():
  exercise_a_save_writes_a_numbered_pair()
  exercise_an_older_snapshot_is_refused_at_the_replace()
  exercise_a_close_raises_the_floor()
  exercise_a_paused_autosave_publishes_nothing_once_the_floor_rises()
  exercise_a_paused_autosave_asks_for_the_marker_when_it_resumes()
  exercise_the_final_commit_follows_a_save_held_inside_its_replace()
  exercise_two_instances_share_one_order()
  exercise_numbers_on_disk_go_on_from_what_another_process_wrote()
  exercise_numbers_go_on_from_a_process_that_wrote_in_between()
  exercise_files_written_before_the_pair_still_load()
  exercise_a_failed_messages_replace_leaves_the_last_snapshot()
  exercise_metadata_is_rebuilt_when_only_messages_were_replaced()
  exercise_the_two_files_are_paired_by_token()
  exercise_a_save_during_a_load_is_not_paired_with_what_was_read()
  exercise_unreadable_metadata_is_rebuilt_from_the_copy()
  exercise_the_head_of_a_transcript_is_read_without_its_messages()
  exercise_a_listing_does_not_wait_for_a_transcript_it_cannot_open()
  exercise_a_cached_listing_opens_only_what_changed_since()
  exercise_a_first_save_that_leaves_no_metadata_is_still_found()
  exercise_a_failed_index_update_keeps_the_save_and_repairs_the_listing()
  exercise_an_older_scan_does_not_bring_back_what_was_deleted()
  exercise_what_waits_for_the_index()
  exercise_a_replace_that_stalls_holds_up_no_other_conversation()
  exercise_a_directory_that_holds_no_conversation_does_not_force_a_rescan()
  exercise_a_row_with_an_unsafe_id_does_not_force_a_rescan()
  exercise_a_number_that_is_no_integer_counts_as_none()
  exercise_closing_before_any_save_reserves_no_number()
  exercise_a_late_close_does_not_raise_the_floor_of_the_next_owner()


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

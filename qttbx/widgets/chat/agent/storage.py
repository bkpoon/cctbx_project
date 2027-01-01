"""Per-project conversation storage.

Layout::

    <project_dir>/.phenix_agent/
      index.json
      conversations/<conv_id>/
        meta.json
        messages.json
        attachments/sha256-<hex>.<ext>
        subagents/<sub_id>.json

Atomic writes via tmp + rename. Lazy directory creation. Content-addressed
attachments (sha256-keyed; automatic dedup within a conversation).

A save is a snapshot of the whole conversation, and each has a number. Two
values are kept for each conversation, for the whole process: the last number
*published* and a *floor*. A save below either is refused at its replace, so
a writer that stalls cannot put an older snapshot over a newer one, and a
turn that has closed (which raises the floor) is not written to by what it
left behind. Two processes can give one number to two saves, so each save also
has a *token*, a random value made for it alone. ``messages.json`` is replaced
first and carries the number, the token and a copy of the metadata;
``meta.json`` follows with the same two. A reader that finds the two files of
different saves, or no ``meta.json``, takes the copy; a load and a listing go
by the same rule.

Between processes the token in ``messages.json`` tells whose transcript is on
disk. Each process remembers the one it last loaded or saved of a
conversation. If another one is there, another process has saved the
conversation since: the lease is *behind*, and saves nothing until the
conversation has been loaded. A save whose replace raised may be on disk all
the same: a server on the network renames the file, and its answer is lost.
Its token is remembered as well, so that what is there is known for ours, for
as long as this process has in memory what that save was to write. A load ends
that. If the server renames the file after it, what is on disk is the only
copy, and the lease is behind as after a save of another process. A file with
no token, from before there were any, goes by its number. Every save makes this
comparison for itself, immediately before it looks at the marker and replaces
the files.

Ownership of a conversation is a *lease*. The ``.open`` marker names a
process, so it cannot tell two owners in one process apart; a table for the
whole process holds at most one live lease for each conversation, whichever
storage object asked. ``acquire_lease`` hands one out with the marker, and
``release_lease`` takes back exactly the lease it is given.

Whatever takes the place of something in a conversation's directory presents
the lease. It is done only for the holder of the live one, and not while
another live process holds the marker, or while the lease is behind:

- A save, which is what writes ``messages.json`` and ``meta.json``.
- A write of a file that another module keeps there, such as the job history.
  Its writer knows nothing of leases. The conversation's owner gives it a
  ``Holder``, and it writes through that.
- ``delete``. Its holder presents the lease. For anybody else it takes one for
  as long as the removal lasts, whatever was saved meanwhile.

Two writes present no lease and are not checked, an attachment and a sub-agent
record. Each is a file of its own, written once under a name that its content
or its id gives it, so it takes the place of nothing. A turn writes them, and a
turn that is over writes none. A window writes attachments as well: the images
of a message, before its turn begins, and one of a reply as it is shown.

A live lease can be without its marker: the marker could not be written, or an
Unlock has cleared it. Each save under such a lease first tries to publish it.
So does a holder's poll, but a run without a window never polls. If the
directory could not be written when the lease was taken, the lease says so
(``Lease.unwritable``), and whoever would leave out a save for that asks first
(``can_write``), which tries as well. Where the conversation has no directory
yet, that begins with what a save begins with. No marker is published for a
lease that is behind, or may be: it can save nothing, and its marker would keep
out the one who has the newer transcript.
One that was published is taken back if the lease is found behind just after,
or by a later save. If that cannot be told just then, or the marker cannot be
removed, it stays, and the next save or poll settles it. A lease that was
behind when it was taken keeps its marker, since its owner loads the
conversation next. One rule goes before these: while a save of ours is inside
its replaces, the marker is published, or kept, whatever is found on disk. Who
came in then would have their save written over when the replace goes through.
While another file is written for the holder, a marker that is there is kept in
the same way, and none is published.

A conversation with no marker can be deleted by another process while a lease
here is live. A poll does not make its directory again to put a marker there. A
save makes the directory, and then the marker, before it writes the files.

Four locks:

============= ============  =============================================
Lock          One for each  Covers
============= ============  =============================================
*write lock*  conversation  One save, from its check to its last replace.
*marker lock* conversation  The removal of a marker of ours: a look whether
                            it is still ours, and the unlink.
*index lock*  chat root     A scan of the conversations with the write of
                            ``index.json`` that follows it. A delete: the
                            removal of the directory with the scan and
                            write that take it out of the index.
*order lock*  process       The numbers, the stamps, the leases and what is
                            being written under them, and the tables of locks.
============= ============  =============================================

The first three are held across file I/O, the last never:

- The write lock: the stamps (number and token) in the two files, then the
  marker, then the two replaces, in this order.
- The marker lock: one read of the marker and its removal.
- The index lock: the index's own scan and write, with what they log, and the
  removal of a directory.

A marker is published under none of the four, and the stamps are looked at
for it before and after. A lease that is given back meanwhile leaves the removal
to whoever is publishing it. What a ``Holder`` writes is written under none of
them either, and a lease that is given back meanwhile leaves the removal to
that write.

No two of the first three are ever held together: a save gives the write lock
back before it brings the index up to date, and before it removes a marker that
a release left to it. A delete takes its lease before the index lock, and gives
it back after. The write lock or the index lock may be held when the
order lock is taken, and nothing is taken under that. So a replace of a
conversation's files that stalls holds up the later saves of that conversation
only, and closing a turn or releasing a lease waits for no replace. One of
``index.json`` that stalls holds up what needs the index.

With the scan and the write in one piece, no scan older than a change is
written over the index that has the change: whoever changed something scans
again afterward. The one exception is a save whose replace of ``meta.json``
failed, which raises instead; a scan that was under way can then leave the
older metadata in the index until the next one. A scan can meet a save between
its two replaces, and then goes by the copy, as above.

All four are of this process. Two processes that rewrite one ``index.json``
can still race; the index is a cache, and the next reindexing save corrects
it.
"""

import collections
import errno
import hashlib
import json
import mimetypes
import os
import socket
import sys
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from qttbx.widgets.chat.agent.conversation import (
  Attachment, ContentBlock, Conversation, ConversationMeta, Message,
  SubagentRecord, TokenUsage)
from qttbx.widgets.chat.agent.paths import chat_root_for


_SCHEMA_VERSION = "1.0"

#: What index.json is expected to CONTAIN, as distinct from the on-disk format
#: it is written in. Bumped when a new class of row starts being listed, so an
#: index cached before that change is rebuilt rather than served stale. Kept
#: separate from _SCHEMA_VERSION because nothing about the file's format
#: changed -- raising that would reject conversation documents an older build
#: still reads perfectly well.
#:
#: 1: conversations only.  2: + read-only subagent transcript views.
_VIEWS_GENERATION = 2

# An atomic-write temp file older than this is treated as an orphan left by a
# hard kill and swept (see ConversationStorage.sweep_stale_tmp). Well above any
# real write, so a concurrent writer's in-flight temp is never hit.
_TMP_STALE_SECONDS = 3600


class ConversationStorage:
  """Read and write conversations under a project's ``.phenix_agent/`` dir.

  Construction does not touch the filesystem. Directories appear lazily on
  first write.

  Parameters
  ----------
  project_dir : str or pathlib.Path
      Project directory whose chat root holds the conversations.
  log : file-like, optional
      Stream for diagnostic messages. Defaults to ``sys.stdout``. A line that
      cannot be written is dropped, and nothing fails for it.
  require_marker : bool, optional
      Can only be true: every save presents the live lease of its
      conversation and is refused without one.

  Raises
  ------
  ValueError
      If ``require_marker`` is false.
  """

  def __init__(self, project_dir, log=None, require_marker=True):
    if not require_marker:
      raise ValueError(
        "require_marker=False: a conversation is written only by the holder "
        "of its marker; the mode that did not enforce this was removed")
    self.project_dir = Path(project_dir)
    self.root = chat_root_for(self.project_dir)
    self.log = log if log is not None else sys.stdout
    # Orphaned atomic-write temps are swept once per instance by an explicit,
    # deferred sweep_stale_tmp() (the GUI schedules it off the constructor).
    # __init__ stays filesystem-free.
    self._swept_stale_tmp = False
    # The real path of the conversations directory, resolved on first need by
    # a call that may touch the filesystem (see _order_key).
    self._order_root = None
    # Set when a save could not update index.json: the next listing rebuilds
    # it from the directories instead of trusting the cached file.
    self._index_stale = False

  def _say(self, line):
    """One line in the log, if that can be written: it may be on the disk that
    is full, and what storage does is not to fail for that. Every line of this
    module goes through here."""
    try:
      print(line, file=self.log)
    except Exception:
      pass

  # ---- conversations -------------------------------------------------------

  def list_conversations(self):
    """Return conversation metadata, rebuilding the index if needed.

    Reads the cached ``index.json``, or rebuilds it from the on-disk
    conversations when the index is missing or corrupt. A save that was
    interrupted between its two files updated no index; the row of its
    conversation comes from the files (see ``_cached_metas``).

    Returns
    -------
    list of ConversationMeta
        Metadata for the stored conversations.
    """
    index_path = self.root / "index.json"
    if not self._index_stale and index_path.exists():
      try:
        with open(index_path, encoding="utf-8") as fh:
          data = json.load(fh)
          written = os.fstat(fh.fileno()).st_mtime_ns
        # An index written before subagent transcripts were listed contains
        # no view rows, and the cache is preferred over the scan -- so without
        # this check every review that already exists on disk stays invisible
        # until some unrelated save happens to rebuild. Self-healing: the
        # rebuild below stamps the current generation.
        if int(data.get("views_generation", 0)) < _VIEWS_GENERATION:
          self._say("storage: index.json predates subagent views; rebuilding")
        elif self._index_misses_a_directory(data):
          # A save whose index update failed, here or in another process,
          # left a conversation on disk that the cached listing lacks.
          self._say(
            "storage: index.json lacks a conversation on disk; rebuilding")
        else:
          return self._cached_metas(data, written)
      except Exception as e:
        self._say("storage: index.json unreadable (%s); rebuilding" % e)
    return self._rebuild_index()

  def load(self, conv_id):
    """Load a conversation's meta and messages.

    Attachments and subagents are loaded on demand, not here.

    The caller then holds what is on disk, so a live lease on the
    conversation that was ``behind`` no longer is, unless another process
    saved once more while this read. Load the conversation one is working on
    only to go on with what this returns: a save of this process that raised
    before the load, and is carried out on disk after it, is taken for
    somebody else's from then on.

    One that is still inside its replace when the load begins, or raises while
    it reads, stays this process's own, as one does that replaces the messages
    in that time. It counts as the later of the two, so that a load beside the
    holder does not get the holder's next save refused. What this returns can
    lack it, and a save of that would go over it. So do not load a conversation
    to go on with it while a save of it is in progress. Nothing in the program
    does.

    Parameters
    ----------
    conv_id : str
        Identifier of the conversation to load.

    Returns
    -------
    Conversation
        The conversation with ``meta`` and ``messages`` populated and
        empty ``attachments`` / ``subagents``.

    Raises
    ------
    libtbx.utils.Sorry
        If the conversation directory does not exist, or a document's
        ``schema_version`` is unsupported.
    """
    from libtbx.utils import Sorry
    view = split_subagent_view_id(conv_id)
    if view is not None:
      return self._load_subagent_view(*view)
    conv_dir = self._conv_dir(conv_id)
    if not conv_dir.exists():
      raise Sorry("Conversation not found: %s" % conv_id)
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      own_writes, raised = entry.own_writes, tuple(entry.raised)
    try:
      messages_doc = _read_json(conv_dir / "messages.json")
      _check_schema_version(messages_doc, str(conv_dir / "messages.json"))
      try:
        meta_doc = _paired_meta(conv_dir, messages_doc)
      except (OSError, ValueError):
        # A meta.json that cannot be read: the copy still can.
        meta_doc = messages_doc.get("meta")
        if not isinstance(meta_doc, dict):
          raise
      _check_schema_version(meta_doc, str(conv_dir / "meta.json"))
      meta = _meta_from_dict(meta_doc)
      messages = [_message_from_dict(m)
                  for m in messages_doc.get("messages", [])]
    except Sorry:
      # Already a clear user-facing error (e.g. unsupported schema_version);
      # surface it unchanged.
      raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
      # Corrupt/partial JSON (json.JSONDecodeError is a ValueError), a
      # missing required key (KeyError), a bad timestamp (ValueError), a
      # wrong-typed field (TypeError, e.g. a non-iterable 'usage';
      # AttributeError, e.g. a content block that is a bare string), or a
      # missing/unreadable file (OSError) -- map all to the documented
      # Sorry-only contract instead of leaking a cryptic raw exception.
      raise Sorry("Conversation '%s' could not be loaded; its files are "
                  "missing or corrupt (%s)." % (conv_id, e))
    self._note_loaded(entry, _stamp_of(messages_doc), own_writes, raised)
    # Attachments and subagents loaded on demand.
    return Conversation(meta=meta, messages=messages,
                        attachments={}, subagents=[])

  def _load_subagent_view(self, parent_id, sub_id):
    """Build a read-only Conversation from a stored subagent record.

    The record already holds the child's whole transcript, so this is a view,
    not a copy: nothing is written, and the returned meta is marked
    ``readonly`` so the window refuses to save, rename or continue it.
    """
    record = self.load_subagent(parent_id, sub_id)
    return Conversation(
      meta=self._subagent_view_meta(parent_id, record),
      messages=list(record.messages),
      attachments={}, subagents=[record])

  def save(self, conv, reindex=True, lease=None):
    """Save a snapshot of ``conv``, numbered as this is called.

    The save of a driver: a rename, a close, a first save. A turn saves
    through ``save_snapshot`` with the number it holds. See there for what is
    written and when a save is refused.

    Parameters
    ----------
    conv : Conversation
        The conversation to persist.
    reindex : bool, optional
        Whether to refresh ``index.json`` afterward.
    lease : Lease, optional
        The writer's lease on the conversation. Without it the save is
        refused.

    Returns
    -------
    bool
        Whether both files were replaced.
    """
    return self.save_snapshot(conv, reindex=reindex,
                              lease=lease) == SAVE_WRITTEN

  def issue_snapshot(self, conv_id):
    """The next snapshot number of a conversation.

    A turn takes one for an autosave before it looks at its own state, so
    that the number its close reserves afterward is always the higher one.

    Returns
    -------
    int
    """
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      entry.issued += 1
      return entry.issued

  def close_snapshot(self, conv_id, lease):
    """Reserve the number of a closed turn's frozen snapshot and raise the
    floor to it.

    Every save numbered before this one is refused from now on, unless it is
    already past its check. Takes the order lock only and touches no file, so
    closing a turn never waits for the filesystem.

    Only the holder of the conversation raises its floor. A turn that was left
    behind can close when the conversation has gone to the next owner in this
    process, and a save of that one may have its number already.

    Parameters
    ----------
    conv_id : str
    lease : Lease or None
        That of the turn.

    Returns
    -------
    int or None
        ``None`` if nothing was reserved: ``lease`` is not the conversation's
        live one, or this storage has not resolved its directory yet, which
        would take a filesystem call. The commit that follows is numbered when
        it is made, and in the first case refused for its lease.
    """
    key = self._order_key(conv_id, resolve=False)
    if key is None:
      return None
    entry = _order_for(key)
    with _order_lock:
      if lease is None or entry.lease is not lease:
        return None
      entry.issued += 1
      entry.floor = entry.issued
      return entry.issued

  def save_snapshot(self, conv, reindex=True, snapshot=None, lease=None):
    """Write ``messages.json`` and ``meta.json`` as one numbered snapshot.

    A transcript that would end in an un-persistable tail -- an assistant
    ``tool_use`` with no following ``tool_result``, or an empty-content assistant
    -- is trimmed to the well-formed prefix first (see ``persistable_prefix``),
    so no caller can freeze an un-resumable conversation on disk. The live
    message list is snapshotted before trimming so a save can run while a
    worker is still appending.

    Directories that are not there are made first. If the marker of the lease
    is not there, this then tries to publish it, unless the lease is behind (see
    ``_restore_marker``). The save goes on whatever comes of that: another
    process that has the conversation, or has saved it, refuses it below, and a
    directory that cannot be written fails it with an error of its own.

    A save that finds the lease behind gives its marker back, so that another
    process can take the conversation. A lease that was behind when it was taken
    keeps it until its owner has loaded the conversation.

    Both temporary files are written under no lock. The save then takes the
    conversation's write lock and is refused if its number is below the last
    one published or below the floor; otherwise ``messages.json`` is replaced,
    then ``meta.json``. A save that stalls before that check publishes
    nothing; one that stalls inside a replace is followed by whatever waits
    behind it on the write lock.

    Parameters
    ----------
    conv : Conversation
        The conversation to persist.
    reindex : bool, optional
        When True (default) refresh ``index.json`` after writing. Mid-turn
        autosaves pass ``reindex=False`` to keep the O(N) index rescan (and the
        extra ``index.json`` write) out of the hot loop. The conversation is
        already listed, so it never appears/disappears mid-turn; the one field
        that does drift is its cached ``updated_at`` in ``index.json``, which
        lags the freshly written ``meta.json`` (each ``append`` bumps
        ``updated_at``) until the next reindexing save at turn end / close /
        rename. Accepted, self-healing trade-off: the sole visible effect is
        that a hard kill mid-turn can leave this conversation ordered by its
        previous turn-end time on the next launch (sidebar order and startup
        auto-restore) until a later reindexing save heals it -- nothing is lost.
        An index that cannot be written does not fail the save: the
        conversation is on disk, and the next listing rebuilds the index.
    snapshot : int, optional
        The number from ``issue_snapshot`` or ``close_snapshot``. ``None``
        numbers the save now.
    lease : Lease, optional
        The writer's lease on the conversation. A save is refused that
        presents none, or one that was revoked. So is any save while another
        live process holds the conversation's marker, or the marker cannot be
        read, whether or not the lease has a marker of its own; and any save
        while the transcript on disk is not the one this process last loaded
        or saved (``Lease.behind``), or the files cannot be read to tell. The
        log says which it was.

    Returns
    -------
    str
        ``SAVE_WRITTEN``; ``SAVE_SUPERSEDED`` when nothing was written because
        a snapshot at least as new is on disk; ``SAVE_REFUSED`` when nothing
        was written because the writer does not hold the conversation, has not
        loaded what another process saved, or cannot tell since the marker or
        the files cannot be read; or because a newer save or a turn that ended
        later came before it and nothing newer is on disk. A refusal is a
        ``SaveRefused``, whose ``reason`` says which it was, for the user.

    Raises
    ------
    libtbx.utils.Sorry
        For a read-only transcript, which owns no directory.
    OSError
        If a file could not be written or replaced. After a failed replace of
        ``meta.json`` the new messages are on disk with the copy of the
        metadata they carry. A replace that raised can have been made all the
        same. The snapshot is then on disk although its save has failed, and
        the next save goes over it as over any other one of this process,
        unless the conversation was loaded in between.
    """
    # A readonly view owns no directory -- writing one would fork the child's
    # transcript into a second, divergent copy that the parent's record no
    # longer matches. Refused loudly rather than silently skipped: a caller
    # that reaches here has a bug (the window gates on meta.readonly), and a
    # no-op would let it report a save that never happened.
    if getattr(conv.meta, "readonly", False):
      from libtbx.utils import Sorry
      raise Sorry("Conversation '%s' is a read-only transcript and cannot be "
                  "saved." % conv.meta.id)
    conv_dir = self._conv_dir(conv.meta.id)
    if lease is not None and not lease.revoked:
      # The directories, then the marker, then the files: nobody else finds a
      # conversation that is about to be written without its marker.
      self._ensure_root()
      conv_dir.mkdir(parents=True, exist_ok=True)
      if self._lacks_marker(lease):
        self._restore_marker(lease)
    if lease is None or lease.revoked:
      # Decided again at the replace, where it counts; this early answer only
      # keeps a writer with no claim from making a directory.
      return self._refuse_save(conv.meta.id, _no_lease(lease))
    entry = _order_for(self._order_key(conv.meta.id))
    token = uuid.uuid4().hex
    with _order_lock:
      if snapshot is None:
        entry.issued += 1
        snapshot = entry.issued
      stamp = _Stamp(entry.base + snapshot, token)
    meta = _meta_to_dict(conv.meta)
    meta["snapshot"], meta["snapshot_token"] = stamp
    # Snapshot the messages up front, THEN trim: a save can run while a worker
    # thread is still appending this turn, and the session drives the SAME
    # Conversation object a driver hands to save(). persistable_prefix returns
    # the live list when nothing needs trimming, so without a private copy the
    # serialization below would race conv.append and could persist an
    # orphaned/empty tail. list(...) is an atomic snapshot under the GIL; the
    # trim then drops any un-persistable tail (see persistable_prefix) so no
    # writer freezes an un-resumable transcript on disk.
    messages = persistable_prefix(list(conv.messages))
    messages_doc = {
      "schema_version": _SCHEMA_VERSION,
      "snapshot": stamp.number,
      "snapshot_token": stamp.token,
      "meta": meta,
      "messages": [_message_to_dict(m) for m in messages],
    }
    targets = [conv_dir / "messages.json", conv_dir / "meta.json"]
    pending = []
    marker_due = False
    try:
      for path, doc in zip(targets, (messages_doc, meta)):
        pending.append(_write_tmp_json(path, doc))
      with entry.write_lock:
        # Decided here, after the write lock is taken. First, is the
        # transcript on disk the one this process holds? Whoever has the
        # marker now, another process may have had it and saved. The save goes
        # by this answer; another thread may change lease.behind. Then the
        # marker, with nothing between it and the first replace: one that
        # another live process holds, or that cannot be read, refuses the
        # write, whether or not the lease has a marker of its own. With none
        # on disk the lease alone decides.
        behind = (entry.lease is lease
                  and self._compare_with_disk(entry, lease, retry=True))
        marker = _marker_state(self._lock_path(conv.meta.id))
        with _order_lock:
          refusal = _refusal(entry, lease, marker, behind)
          if refusal is not None and behind:
            lease.behind = True        # a poll may have cleared it meanwhile
            if marker in (_MARKER_OURS, _MARKER_UNREADABLE) \
               and not lease._loads_next:
              # Our marker was settled, or never questioned, before the other
              # transcript was there. It is given back below. With the write
              # lock held here, no save of ours is inside its replaces.
              lease._on_trial = True
          if refusal is None:
            if snapshot < entry.published or snapshot < entry.floor:
              if entry.written >= snapshot:
                return SAVE_SUPERSEDED
              return SaveRefused(_NEWER_FAILED if snapshot < entry.published
                                 else _ENDED_LATER)
            entry.published = snapshot
            entry.writing += 1
            entry.replacing = stamp
        if refusal is None:
          try:
            # Messages first: whatever interrupts the pair after this leaves
            # the new transcript with the metadata that belongs to it.
            for path in targets:
              _atomic_replace(pending[0], path)
              pending.pop(0)
              with _order_lock:
                entry.held = stamp
                entry.replacing = None
                entry.own_writes += 1
                if path == targets[0]:
                  lease.behind = False     # whatever a poll found before this
                  lease._loads_next = False
            with _order_lock:
              entry.written = max(entry.written, snapshot)
              lease.unwritable = False
          finally:
            with _order_lock:
              if entry.replacing is not None:      # its replace has raised
                entry.raised.append(entry.replacing)
                entry.replacing = None
              entry.writing -= 1
              entry.ended += 1
              marker_due = _take_marker_due(entry)
    finally:
      if marker_due:
        # A release that arrived during this write left the marker for it to
        # remove: until now nobody else could be let in.
        self._drop_marker(entry, conv.meta.id)
      for tmp in pending:
        _unlink_quietly(tmp)
    if refusal is not None:
      if behind and lease._on_trial:
        # Only this comparison could tell that the marker may not stay, and the
        # next save can be a long time away. It goes the way of any marker on
        # trial: one that cannot be removed now is removed at the next look.
        self._restore_marker(lease)
      return self._refuse_save(conv.meta.id, refusal)
    if reindex:
      try:
        self._refresh_index()
      except Exception as e:
        self._index_stale = True
        self._say("storage: index.json was not updated (%s); the next listing "
                  "rebuilds it" % e)
    return SAVE_WRITTEN

  def delete(self, conv_id, lease=None):
    """Delete a conversation's on-disk directory, then reindex.

    Removes the conversation's directory (its ``meta.json`` /
    ``messages.json`` / ``attachments`` / ``subagents``) so it disappears
    from ``list_conversations``, then rewrites the index from the remaining
    on-disk conversations.

    Without ``lease`` this takes the conversation's lease for itself and gives
    it back at the end, also if the removal fails; one that somebody has is not
    deleted. With ``lease`` its holder deletes it, if it may write it (see
    ``write_refusal``). That lease stays live, to be given back as ever; the
    marker has gone with the directory. If it is given back while the directory
    is being removed, nobody else in this process is let in before that is over.

    The marker is removed after everything else, and then the directory. So
    another process that asks for the conversation is refused as long as a file
    of it is there, unless no marker could be written or an **Unlock** took it
    away. One that asks between the marker and the directory finds nothing of
    the conversation, and can make the removal of the directory fail. If the
    removal fails on its way, what was removed by then is gone.

    Parameters
    ----------
    conv_id : str
        Identifier of the conversation to delete.
    lease : Lease, optional
        The caller's lease on the conversation, if it has it.

    Raises
    ------
    libtbx.utils.Sorry
        If ``conv_id`` is unsafe as a path segment, or no such conversation
        exists (matching ``load``'s not-found contract), before any lease is
        asked for. If the conversation is not the caller's to delete: the
        message says whether it is open in another phenix.agent or in use in
        this one, or why ``lease`` does not do. Nothing is removed then.
    OSError
        If the directory could not be removed, or the index not be written.
    """
    from libtbx.utils import Sorry
    # A child transcript is part of its parent's record, not a conversation of
    # its own: deleting it here would strip evidence out of a conversation the
    # user did not ask to change. Deleting the parent still takes its reviews
    # with it, which is the only place that decision belongs.
    if split_subagent_view_id(conv_id) is not None:
      raise Sorry("'%s' is a read-only transcript belonging to another "
                  "conversation; delete that conversation instead." % conv_id)
    # _conv_dir validates conv_id via _safe_segment (rejects path
    # separators / '..' / absolute ids), so the join cannot escape the
    # chat root.
    conv_dir = self._conv_dir(conv_id)
    if not conv_dir.exists():
      raise Sorry("Conversation not found: %s" % conv_id)
    # Defense in depth before a destructive removal: confirm the resolved
    # target really sits directly under this project's conversations dir
    # (a conv id that resolves elsewhere -- e.g. through a symlink -- is
    # refused rather than followed).
    conv_root = (self.root / "conversations").resolve()
    resolved = conv_dir.resolve()
    if conv_root not in resolved.parents:
      raise Sorry("Refusing to delete outside the chat root: %s" % conv_id)

    def remove():
      with self._index_lock():
        _remove_directory(resolved)
        self._refresh_index()

    if lease is None:
      _status, taken = self.acquire_lease(conv_id)
      if taken is None:
        raise Sorry("Conversation '%s' was not deleted: %s."
                    % (conv_id, self._who_has(conv_id)))
      try:
        remove()
      finally:
        self.release_lease(taken)
      return
    entry, refusal = self._look(conv_id, lease, begins=True)
    if refusal is not None:
      raise Sorry("Conversation '%s' was not deleted: %s."
                  % (conv_id, refusal[1].reason))
    self._make(entry, conv_id, remove)

  def _who_has(self, conv_id):
    """Who keeps a conversation from being taken, for the user: asked when
    ``acquire_lease`` has just said that it is held."""
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      here = entry.lease is not None or entry.claim is not None
    if here:
      return "it is in use in this phenix.agent"
    if _marker_state(self._lock_path(conv_id)) == _MARKER_UNREADABLE:
      return ("its lock file (.open) cannot be read, so another phenix.agent "
              "may have it open")
    return "it is open in another phenix.agent"

  # ---- attachments ---------------------------------------------------------

  def store_attachment(self, conv_id, data, mime):
    """Store attachment bytes content-addressed by their sha256.

    Idempotent: writing the same bytes twice produces one file.

    Parameters
    ----------
    conv_id : str
        Conversation the attachment belongs to.
    data : bytes
        The attachment bytes.
    mime : str
        MIME type, used to choose the file extension.

    Returns
    -------
    Attachment
        Reference to the stored bytes, keyed by their sha256.
    """
    self._ensure_root()
    sha = hashlib.sha256(data).hexdigest()
    ext = mimetypes.guess_extension(mime) or ".bin"
    fname = "sha256-%s%s" % (sha, ext)
    att_dir = self._conv_dir(conv_id) / "attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    fpath = att_dir / fname
    if not fpath.exists():
      _atomic_write_bytes(fpath, data)
    return Attachment(sha256=sha, mime=mime, path=fname)

  def load_attachment(self, conv_id, sha256):
    """Load attachment bytes by their sha256.

    Parameters
    ----------
    conv_id : str
        Conversation the attachment belongs to.
    sha256 : str
        Hex sha256 of the attachment bytes.

    Returns
    -------
    bytes
        The stored attachment bytes.

    Raises
    ------
    libtbx.utils.Sorry
        If ``sha256`` is unsafe as a path segment, or no matching
        attachment exists.
    """
    import glob as _glob
    sha256 = _safe_segment(sha256, "attachment")
    att_dir = self._conv_dir(conv_id) / "attachments"
    # _glob.escape neutralizes any glob metacharacters in the (validated)
    # sha so it is matched literally, not as a pattern.
    matches = sorted(att_dir.glob("sha256-%s.*" % _glob.escape(sha256)))
    if not matches:
      from libtbx.utils import Sorry
      raise Sorry("Attachment not found: sha256=%s" % sha256)
    with open(matches[0], "rb") as fh:
      return fh.read()

  # ---- subagents -----------------------------------------------------------

  def store_subagent(self, conv_id, record):
    """Write a subagent record atomically under the conversation, then reindex.

    The reindex is what puts the finished child in the sidebar: the index is a
    cache of conversation metas and ``list_conversations`` prefers it, so
    without this the review would exist on disk but stay invisible until some
    unrelated save happened to rebuild the index. Storing a record happens once
    per child, so the O(N) rescan is not on any hot path.
    """
    self._ensure_root()
    sub_dir = self._conv_dir(conv_id) / "subagents"
    sub_dir.mkdir(parents=True, exist_ok=True)
    path = sub_dir / ("%s.json" % _safe_segment(record.sub_id, "subagent"))
    atomic_write_json(path, _subagent_to_dict(record))
    self._refresh_index()

  def load_subagent(self, conv_id, sub_id):
    """Load a subagent record by its id.

    Parameters
    ----------
    conv_id : str
        Conversation the subagent belongs to.
    sub_id : str
        Identifier of the subagent record.

    Returns
    -------
    SubagentRecord
        The loaded subagent record.

    Raises
    ------
    libtbx.utils.Sorry
        If ``sub_id`` is unsafe as a path segment, or no record exists.
    """
    path = (self._conv_dir(conv_id) / "subagents"
            / ("%s.json" % _safe_segment(sub_id, "subagent")))
    if not path.exists():
      from libtbx.utils import Sorry
      raise Sorry("Subagent record not found: %s" % sub_id)
    return _subagent_from_dict(_read_json(path))

  def conv_dir(self, conv_id):
    """Public path to a conversation's directory (creates nothing)."""
    return self._conv_dir(conv_id)

  # ---- open marker (concurrent-launch safety) ------------------------------

  def _lock_path(self, conv_id):
    return self._conv_dir(conv_id) / ".open"

  def acquire_lease(self, conv_id):
    """Take the conversation for one owner in this process, with its marker.

    Returns
    -------
    status : str
        ``LOCK_ACQUIRED``, ``LOCK_HELD`` or ``LOCK_UNAVAILABLE``; see
        ``_take_marker``.
    lease : Lease or None
        ``None`` with ``LOCK_HELD``: another process holds the marker, or the
        conversation already has a live lease in this process, whichever
        storage object took it. Otherwise a lease. It has no marker in the
        two cases where a caller may go on with none: a directory that cannot
        be written (``lease.unwritable``), and a marker that could not be
        written although the directory can be, or may be
        (``LOCK_UNAVAILABLE``), for which the caller shows its warning. In
        both, each save under the lease tries to publish the marker again.
        Without a marker of its own the owner is still refused once another
        live process has taken the conversation (see ``save_snapshot``). The
        lease is ``behind`` if this process has not loaded what is on disk;
        then load the conversation, or load it again, before saving it. It
        keeps its marker until then, also through a save that is refused.
    """
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      if entry.lease is not None or entry.claim is not None:
        return LOCK_HELD, None
      entry.claim = "acquiring"        # nobody else while the marker is taken
      entry.marker_fault = None        # a new owner is told of it once more
    lease = None
    status = LOCK_HELD
    try:
      status, unwritable = self._take_marker(conv_id)
      if status != LOCK_HELD:
        taken = Lease(conv_id, self._order_key(conv_id),
                      has_marker=(status == LOCK_ACQUIRED and not unwritable),
                      unwritable=bool(unwritable))
        self._compare_with_disk(entry, taken)     # a notice for the caller
        taken._loads_next = taken.behind
        lease = taken
    finally:
      with _order_lock:
        entry.claim = None
        entry.lease = lease
    return status, lease

  def release_lease(self, lease):
    """Give a lease back: revoke it, then remove its marker.

    The lease is revoked first, so nothing that presents it can begin any more:
    no save, no write through a ``Holder`` that goes by it, no ``delete``. The
    floor goes above every number issued under it. The marker is removed
    next -- unless one of those is in progress, or an attempt to publish this
    very marker, in which case its removal is handed to whichever of them is
    over last. This waits for none of them. Until the marker is gone nobody
    else, in this process or another, is let in. If the lease has no marker
    nobody else in this process is until all of them are over: one that loads
    the conversation earlier would save it over what they write.

    A lease that is no longer the conversation's (an older one, presented by
    a release that runs late) releases nothing, so it cannot remove the
    marker of the owner that came after.
    """
    if lease is None:
      return
    entry = _order_for(lease._key)
    drop_now = False
    with _order_lock:
      current = entry.lease is lease
      if current:
        entry.lease = None
        lease.revoked = True
        entry.floor = max(entry.floor, entry.issued + 1)
        # With no marker as well, nobody else of this process comes in before
        # what is in progress is over: a load waits for no lock, and what it
        # returns would be saved over what lands after it.
        if lease.has_marker or entry.in_progress():
          entry.claim = "releasing"
          if entry.in_progress():
            entry.marker_due = True
          else:
            drop_now = True
    if not current:
      self._say("storage: a release named a lease that conversation %s no "
                "longer has; nothing was released" % lease.conv_id)
      return
    if drop_now:
      self._drop_marker(entry, lease.conv_id)

  def defend_lease(self, lease):
    """Check that the marker behind a live lease is still ours, and put it
    back if it is not. What a holder asks on its poll.

    A marker that was cleared (an explicit Unlock elsewhere) or never could be
    written is published again, also for a lease whose directory could not be
    written (``lease.unwritable``): it may be by now. One that another live
    process has taken is left alone: the lease stays this owner's, but its
    writes are refused at the replace for as long as the marker is foreign, and
    a later call heals it once the other holder is gone. If that one saved the
    conversation, the lease is ``behind`` from then on: its writes stay refused,
    and no marker is published for it, until the conversation has been loaded
    again. This call says so to the holder; each save finds it out for itself.
    Only while a save of this process is inside its replaces is the marker put
    back all the same. If another process has deleted the conversation, its
    directory is not made again for a marker; the next save makes both.
    If the files cannot be read to tell, nothing is published either, and the
    next call looks again, also with the marker in place. One that was published
    just before they could not be read stays until then.

    Returns
    -------
    str
        ``LOCK_ACQUIRED`` -- the marker is ours, or could not be read just now,
        which is inconclusive and never a demotion. Also if there is none, and
        nobody else has taken the conversation: the directory cannot be
        written or is gone, or the lease is behind or may be.
        ``LOCK_HELD`` -- another live process holds it, or the lease was given
        back. ``LOCK_UNAVAILABLE`` -- it could not be written, for a passing
        reason, or because it is denied in a directory that can be written.
    """
    if lease is None or lease.revoked:
      return LOCK_HELD
    state = _marker_state(self._lock_path(lease.conv_id))
    if _tells_nothing_new(lease, state):
      if lease._compare_due:
        self._compare_with_disk(_order_for(lease._key), lease)
      return LOCK_ACQUIRED
    # This compares as well: another process may have saved while the marker
    # was not ours.
    status, _unwritable = self._restore_marker(lease)
    return LOCK_ACQUIRED if status == _LOCK_WITHHELD else status

  def can_write(self, lease):
    """Whether the directory behind a live lease can be written now.

    Asked before a save is left out because the lease says ``unwritable``, and
    by a holder that is about to leave a conversation it could not save so far.
    For such a lease the marker is tried again, and with it the conversation's
    directory; if the lease is behind, the directory alone. One that is gone is
    left so: whether it could be made is what is tried then. If there is no
    directory, this begins with what a save begins with, which gives the
    directories above their owner's permission back if it was taken away. If
    there is one, those are left as they are: a project can be closed on
    purpose. For any other lease the answer costs nothing. File I/O, so no
    caller holds a lock across this.

    Parameters
    ----------
    lease : Lease or None

    Returns
    -------
    bool
        ``False`` if the directory still cannot be written, and without a live
        lease. ``True`` promises no save: another process may hold the
        conversation or have saved it, or the disk may have another fault. The
        save finds that out and reports it.
    """
    if lease is None or lease.revoked:
      return False
    if not lease.unwritable:
      return True
    _status, unwritable = self._restore_marker(lease)
    return not unwritable

  def write_refusal(self, lease):
    """Whether a write to a conversation's directory may be made for the holder
    of ``lease`` now.

    Asked without writing: by whoever has something to leave out, or to say, if
    the conversation is not theirs to write any more. The answer can be out of
    date as soon as it is given. To write, use ``write_under`` or a ``Holder``,
    which ask by themselves.

    This reads the marker. It compares the transcript on disk with the one this
    process holds only if another process can have saved it: if the marker is
    not ours or not settled, or the last comparison could not be made, and it is
    not known already that the lease is behind. What it finds is noted in
    ``lease.behind``, as by a poll. It puts no marker there, makes no directory,
    removes nothing and logs nothing, and holds up no save. Any thread can call
    it, also while the lease is given back.

    The reasons are those of a save, and the answer is mostly the one that a
    save would get, but not always, since each save makes the comparison and
    clears ``behind`` by it:

    - Under our own settled marker this allows a write. A save is refused if
      another process's replace, which had stalled, went through meanwhile.
    - A lease that is known to be behind is refused here until the conversation
      is loaded. A save goes through if what the other process saved has been
      deleted since; after that this allows a write again.
    - A save can also be refused for its number, which is no matter of this.

    Parameters
    ----------
    lease : Lease or None

    Returns
    -------
    SaveRefused or None
        ``None`` if it may. Otherwise ``reason`` says why not, in the words of a
        refused save: there is no lease, or it is no longer the conversation's;
        another live process holds the marker, or it cannot be read; another
        process saved the conversation since it was loaded here
        (``Lease.behind``), or the files cannot be read to tell. That the
        directory cannot be written is no reason: the writer finds that out.
    """
    if lease is None:
      return _no_lease(None)[1]
    _entry, refusal = self._look(lease.conv_id, lease)
    return None if refusal is None else refusal[1]

  def write_under(self, lease, what, write):
    """Make one write to a conversation's directory for the holder of ``lease``,
    if the lease allows it. For every file but the transcript, which
    ``save_snapshot`` writes, and for a removal of one as well.

    A writer that can outlive its owner uses a ``Holder``, which the owner makes
    for it, so that it cannot come to present the lease of the next one.

    While ``write()`` runs, our marker stays. A ``release_lease`` that comes
    meanwhile revokes the lease at once, and leaves the removal of the marker to
    this, which makes it when ``write()`` is over; until then nobody else gets
    the conversation. Another process can come in all the same by an **Unlock**,
    or if there was no marker.

    Nothing closes the moment between the look and the write: another process
    that takes the conversation just then has its file written over.

    Two writes under one lease can run at once, and be over in any order:
    nothing here puts them in one. Whoever replaces a file as a whole from what
    it has in memory keeps its own writes of it in order, from the look at the
    memory to the replace, also where two objects write one file.

    A write is allowed in a conversation that was deleted, by its holder or, if
    it had no marker, by another process: nobody has it, and nothing of it is on
    disk. So a directory that is not there can mean that. ``write`` finds this
    out, and its caller decides: if it makes the directory, that is there again
    with nothing but this file in it, and stays when the lease is given back.

    Parameters
    ----------
    lease : Lease or None
    what : str
        What is written, for the log: ``"the job history"``.
    write : callable
        ``write()`` makes the write. It is called once, on this thread and under
        no lock of storage, or not at all. Use ``atomic_write_json`` for a file
        that is replaced as a whole.

    Returns
    -------
    str
        ``SAVE_WRITTEN``, or a ``SaveRefused``, whose ``reason`` is that of
        ``write_refusal``: ``write`` was not called, and the log has a line that
        says what was not written and why.

    Raises
    ------
    BaseException
        Whatever ``write()`` raises.
    """
    return self._write_under(
      None if lease is None else lease.conv_id, lease, what, write)

  def holder(self, conv_id, lease_of):
    """What the owner of a conversation hands to a writer of another file in
    its directory (see ``Holder``).

    Parameters
    ----------
    conv_id : str
    lease_of : callable or None
        ``lease_of()`` returns the lease that the owner has for the conversation
        now, or ``None``. It is asked once here, and then at each look and each
        write until it has shown a live one; on the thread of whoever makes
        that, so it takes no lock and waits for nothing. Make the holder once
        the lease is there. If the writer has to have it earlier, call its
        ``refusal()`` once when the lease is there: one that was not asked under
        this lease goes by the next one. ``None`` for a writer that is made for
        nobody: it is refused every write.

    Returns
    -------
    Holder
    """
    return Holder(self, conv_id, lease_of)

  def _look(self, conv_id, lease, begins=False):
    """Decide whether a write to the directory of ``conv_id`` may be made for
    the holder of ``lease`` now (see ``write_refusal``).

    Parameters
    ----------
    conv_id : str or None
        ``None`` with no lease, if it is not known.
    lease : Lease or None
    begins : bool, optional
        Count a write that is allowed as begun, in one step with the decision.
        The caller makes it with ``_make``, which counts it as over.

    Returns
    -------
    entry : _ConversationOrder or None
        ``None`` with no lease.
    refusal : tuple or None
        As ``_refusal``.
    """
    if lease is None:
      return None, _no_lease(None)
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      if entry.lease is not lease:       # nothing on disk changes that
        return entry, _no_lease(lease)
    marker = _marker_state(self._lock_path(conv_id))
    with _order_lock:
      # Asked after the marker was read. If a poll or a save was just putting it
      # there, it is ours and says nothing yet: they have to compare once more.
      known = not lease._compare_due and (lease.behind or (
        not entry.publishing and _tells_nothing_new(lease, marker)))
      behind = lease.behind
    if not known:
      behind = self._compare_beside_others(entry, lease)
    with _order_lock:
      refusal = _refusal(entry, lease, marker, behind)
      if refusal is None and begins:
        entry.other_writes += 1
    return entry, refusal

  def _write_under(self, conv_id, lease, what, write):
    """``write_under``, for a caller that knows the conversation also if it has
    no lease."""
    entry, refusal = self._look(conv_id, lease, begins=True)
    if refusal is not None:
      logged, answer = refusal
      self._say("storage: a write of %s%s %s; nothing was written" % (
        what, "" if conv_id is None else " of conversation %s" % conv_id,
        logged))
      return answer
    self._make(entry, conv_id, write)
    return SAVE_WRITTEN

  def _make(self, entry, conv_id, write):
    """Make a write that ``_look`` has allowed and counted as begun. If the
    lease was given back meanwhile, this removes the marker after it."""
    try:
      write()
    finally:
      with _order_lock:
        entry.other_writes -= 1
        marker_due = _take_marker_due(entry)
      if marker_due:
        self._drop_marker(entry, conv_id)

  def first_save(self, conversation):
    """Take the lease of a new conversation and save it, in that order.

    Every path that creates a conversation comes through here, so that none
    is on disk, or in the index, before its marker is.

    Returns
    -------
    status : str
    lease : Lease or None
        As ``acquire_lease``, or ``LOCK_ACQUIRED`` if the save found the
        marker could be published after all. With ``LOCK_HELD`` nothing was
        saved. For a directory that cannot be written nothing was saved
        either, and the lease says so (``lease.unwritable``): the program still
        starts, and a later save under the lease tries again.

    Raises
    ------
    Exception
        If the save fails after the lease was taken. The lease is released
        first, which removes the marker it made. If the save was refused it is
        an ``OSError``, and its text is the reason (``SaveRefused.reason``).
    """
    if getattr(conversation.meta, "readonly", False):
      from libtbx.utils import Sorry
      raise Sorry("Conversation '%s' is a read-only transcript and cannot be "
                  "saved." % conversation.meta.id)
    status, lease = self.acquire_lease(conversation.meta.id)
    if lease is None or lease.unwritable:
      return status, lease
    try:
      saved = self.save_snapshot(conversation, lease=lease)
      if saved == SAVE_REFUSED:
        raise OSError(saved.reason)
    except BaseException:
      self.release_lease(lease)
      raise
    return (LOCK_ACQUIRED if lease.has_marker else status), lease

  def _lacks_marker(self, lease):
    """Whether a save under a live lease has a marker to publish first: there
    was none for the lease so far, or the one we had is gone. Also if it is not
    settled yet that the marker we have may stay. If there is one that another
    live process holds, or that cannot be read, the save is refused for it, and
    nothing is tried here."""
    if lease.revoked:
      return False
    return not lease.has_marker or lease._on_trial or _marker_state(
      self._lock_path(lease.conv_id)) in (_MARKER_ABSENT, _MARKER_STALE)

  def _restore_marker(self, lease):
    """Try to publish the marker of a live lease that has none on disk.

    For a save and for a holder's poll, each on its own thread, under no lock.
    The lease can be given back meanwhile. The marker is then removed again
    here, and nobody else is let in before that (see ``release_lease``).

    A lease that is behind gets no marker, nor does one of which that cannot be
    told now, except while a save of ours is inside its replaces (see
    ``_settle_marker``). This compares before the attempt. Another process can
    take the conversation, save it and leave between that and the marker, so it
    compares once more with the marker in place. Until that says that the lease
    may keep it, the marker is on trial, and ``_settle_marker`` decides.

    ``lease.unwritable`` is cleared if this attempt wrote in the directory, and
    by nothing else here. It is not set: a lease that could save so far goes on
    to a save that fails and says so.

    Returns
    -------
    status : str
    unwritable : bool or None
        As ``_take_marker``; ``_LOCK_WITHHELD`` also for a marker that was
        taken back. If the lease was given back, ``LOCK_HELD`` and ``True``:
        there is nothing to write under it.
    """
    entry = _order_for(lease._key)
    with _order_lock:
      if entry.lease is not lease:
        return LOCK_HELD, True
      entry.publishing += 1
    status, unwritable = LOCK_UNAVAILABLE, None
    try:
      behind = lease.behind
      if lease._compare_due or not behind:         # else it is known
        behind = self._compare_with_disk(entry, lease)
      status, unwritable = self._take_marker(lease.conv_id)
      ours = status == LOCK_ACQUIRED and not unwritable
      if ours:
        behind = self._compare_with_disk(entry, lease)
      if ours or lease._on_trial:
        if self._settle_marker(entry, lease, behind) and ours:
          status = _LOCK_WITHHELD
    finally:
      with _order_lock:
        entry.publishing -= 1
        if entry.lease is not lease:
          status, unwritable = LOCK_HELD, True
        elif unwritable is False:
          lease.unwritable = False
          if status != LOCK_UNAVAILABLE:
            entry.marker_fault = None  # the next failure is news
          if status == LOCK_ACQUIRED:
            lease.has_marker = True
        marker_due = _take_marker_due(entry)
      if marker_due:
        self._drop_marker(entry, lease.conv_id)
    return status, unwritable

  def _settle_marker(self, entry, lease, behind):
    """Decide about a marker on trial: one of ours that is on disk, or was,
    while it was not known that ``lease`` may have it, or when a save found
    that it may not.

    It is taken back if the lease is behind, and only then: it would keep out
    the one who has the newer transcript. If the files could not be read to
    tell, it stays.

    While a save of ours is inside its replaces the marker is ours to hold,
    whatever was found on disk: another process that is let in then would have
    its save written over when they go through. So it stays here, and
    ``_take_marker`` puts it back if it is gone. It stays as well while another
    file is written for the holder, which was allowed before this was found.

    The next attempt decides again, as it does if the marker could not be
    removed.

    Parameters
    ----------
    entry : _ConversationOrder
    lease : Lease
    behind : bool or None
        What this attempt found out last, as ``_compare_with_disk`` answers. It
        does not go by ``lease.behind`` alone: a comparison of another thread
        that read the files earlier, and is over later, can have cleared that.
        But if that is set, another thread has found since what this attempt
        did not, and the lease is behind all the same. With ``None``, and while
        another look is owed since a save or a load of ours may have put the
        answer out of date, ``lease.behind`` alone counts, and the marker stays
        on trial.

    Returns
    -------
    bool
        Whether the marker was taken back.
    """
    with _order_lock:
      unsure = behind is None or lease._compare_due
      behind = lease.behind if unsure else behind or lease.behind
      take_back = behind and not (entry.writing or entry.other_writes)
      lease._on_trial = behind or unsure
    if not take_back or not self._remove_our_marker(lease.conv_id):
      return False
    with _order_lock:
      lease._on_trial = False
    return True

  def _compare_with_disk(self, entry, lease, retry=False):
    """Set ``lease.behind``: whether the transcript on disk is another one than
    this process last loaded or saved.

    One of a save of ours that raised is ours all the same, until the
    conversation is loaded again. If it is found on disk, it is the one this
    process holds from then on.

    The numbers of our next saves go on above both files' at the same time.
    Files that carry no token are told apart, and paired, by the number alone.

    Parameters
    ----------
    entry : _ConversationOrder
    lease : Lease
    retry : bool, optional
        For ``_read_json``. A save, which decides by this, waits for a file
        that is in use; the others only pass it on, and may be on the GUI's
        thread.

    Returns
    -------
    bool or None
        The answer, for the caller to go by: ``lease.behind`` is the holder's
        notice, and another thread may change it. ``None`` if the files could
        not be read; ``lease.behind`` is then what it was, and the comparison
        is still due.
    """
    conv_dir = self._conv_dir(lease.conv_id)
    with _order_lock:
      own_writes, held, ended, loads = (
        entry.own_writes, entry.held, entry.ended, entry.loads)
    try:
      on_disk, highest = _transcript_on_disk(conv_dir, retry)
    except OSError:
      with _order_lock:
        lease._compare_due = True
      return None
    with _order_lock:
      strange = on_disk is not None and not entry.is_ours(on_disk)
    # A process that holds no transcript of it yet loads it next, and finds out
    # by that.
    if held is not None and strange \
       and _is_damaged(conv_dir / "messages.json"):
      on_disk = None
    with _order_lock:
      # A save to come was issued a number above the last one published here.
      entry.base = max(entry.base, highest - entry.published)
      behind = on_disk is not None and not entry.is_ours(on_disk)
      # If a save of ours replaced the messages meanwhile, what was read is no
      # longer there, and that save has made the comparison. Never so in a
      # save, which has the write lock. A load that has said meanwhile what this
      # process holds compares as well. What was read here can be older than the
      # load, a save of ours that is one no longer; or newer, and then it is
      # news. The next look tells.
      crossed = behind and entry.loads != loads
      if entry.own_writes == own_writes and not crossed:
        lease.behind = behind
      # A save that raised and is on disk, or one still inside its replace. Not
      # if something else was loaded or saved since the file was read: then that
      # is held, and it is the later one.
      if entry.tried_to_save(on_disk) and entry.held == held != on_disk:
        entry.held = on_disk
      # What is found while a save of ours is inside its replaces is out of date
      # when that save is over, and that may be so by now.
      lease._compare_due = behind and (
        entry.writing > 0 or entry.ended != ended or crossed)
    return behind

  def _compare_beside_others(self, entry, lease):
    """``_compare_with_disk`` for a look that goes by the answer and, unlike a
    save, has no lock that keeps a save or a load of ours from crossing it.

    One that replaces the messages, or loads them, while the files are read
    makes an answer of "another transcript" out of date. It is then not noted
    in ``lease.behind``, and the files are read once more. If that is crossed as
    well, what the other one found counts.
    """
    for _ in range(2):
      behind = self._compare_with_disk(entry, lease)
      if not behind or lease.behind:
        return behind
    return lease.behind

  def _note_loaded(self, entry, stamp, own_writes, raised):
    """A load that began when ``entry.own_writes`` was ``own_writes``, and
    ``entry.raised`` held the stamps ``raised``, returns the snapshot with this
    ``_Stamp``.

    What the saves in ``raised`` were to write is in nobody's memory from now
    on, unless it is what was loaded. One that raised since the load began, or
    is still inside its replace, counts as later than the load, as one does that
    has replaced the messages since.
    """
    with _order_lock:
      entry.base = max(entry.base, stamp.number - entry.published)
      if entry.own_writes == own_writes:       # else our save is the later one
        entry.held = stamp
        entry.loads += 1
        entry.forget_raised(raised)
      lease = entry.lease
      if lease is not None:
        lease._loads_next = False
    if lease is not None:
      # Another process may have saved since the file was read.
      self._compare_with_disk(entry, lease, retry=True)

  def _refuse_save(self, conv_id, refusal):
    """Log a refusal, one of ``_refusal``'s, and return it to the writer."""
    logged, answer = refusal
    self._say("storage: a save of conversation %s %s; nothing was written"
              % (conv_id, logged))
    return answer

  def _drop_marker(self, entry, conv_id):
    """Remove our marker for a released lease and let the next owner in."""
    try:
      self._remove_our_marker(conv_id)
    finally:
      with _order_lock:
        entry.claim = None

  def _remove_our_marker(self, conv_id):
    """Best effort. A marker of anybody else stays. Returns whether none of
    ours is left, as far as can be told: one that is there and cannot be read
    may be ours.

    One thread at a time does this for a conversation. A poll and a save can
    both have decided to take the marker back. When the first of them has
    removed it, another process can take the conversation, and the second one
    then looks at the marker of that one.
    """
    p = self._lock_path(conv_id)
    with _order_for(self._order_key(conv_id)).marker_lock:
      try:
        if _marker_state(p) == _MARKER_OURS:
          p.unlink()
      except OSError:
        pass
    return _marker_state(p) not in (_MARKER_OURS, _MARKER_UNREADABLE)

  def _take_marker(self, conv_id):
    """Try to publish this process's ``.open`` marker for a conversation.

    Two phenix.agent processes on one project must not both drive a single
    conversation: ``save`` is a whole-file rewrite, so the last to finish a turn
    silently clobbers the other's messages. The marker holds ``<pid>@<hostname>``
    and is published ATOMICALLY -- written to a unique temp, then ``os.link``ed
    into place -- so it never appears empty or partially written, even over NFS
    (no mid-write window, no grace heuristic). A marker left by a crashed process
    on THIS host (dead PID) is stolen; one held by another live local process, or
    by any process on a DIFFERENT host (whose PID we cannot check), is not.

    BEST-EFFORT on network filesystems. The steal path is classify-then-rename,
    with no atomic compare-and-swap on NFS/SMB, so a transient EIO/ESTALE at the
    wrong instant plus a concurrent holder can still let two writers through a
    narrow window -- an inherent limit, not a bug to keep chasing. The backstop
    is that a holder republishes a marker cleared from under it, and the
    explicit Unlock frees a genuinely dead holder's marker.

    Likewise on WINDOWS a concurrent marker read (another window's 2s sidebar
    lock scan) can briefly block the stale-marker steal (``os.rename`` below) or a
    release (``os.unlink``) -- CPython opens without ``FILE_SHARE_DELETE`` --
    surfacing as a transient ``LOCK_UNAVAILABLE`` or a momentarily un-cleared
    marker, both healed by the next poll / acquire. (The whole-file ``save`` /
    autosave replace is retried instead; see ``_atomic_replace``.)

    For an owner that is just taking the conversation, which loads it next, and
    for a live lease that has no marker. If that lease is behind, or may be,
    nothing is published, unless a save of ours is inside its replaces (see
    ``_settle_marker``). Nor is it for a live lease whose directory is gone,
    because another process has deleted the conversation: a save makes the
    directory before it comes here, and nobody else does if there was one. Where
    the lease says ``unwritable`` and there is no directory, this begins with
    what a save begins with (``_ensure_root``). If nothing is published for such
    a lease, whether the directory can be written is still tried, with a
    temporary file alone.

    Returns
    -------
    status : str
        ``LOCK_ACQUIRED`` -- the marker is ours, or the dir is permanently
        unwritable, so there is nothing to coordinate and launch must still
        proceed; ``LOCK_HELD`` -- another live process holds it (here or on
        another host); ``LOCK_UNAVAILABLE`` -- the marker could not be written
        for a TRANSIENT reason (ENOSPC/EIO/ESTALE/...), or it alone is denied,
        for as long as that lasts, in a directory where other files can be
        written. Saves go through and nobody is kept out, so the caller should
        proceed with a warning rather than skip or silently claim it;
        ``_LOCK_WITHHELD`` -- none was tried, for a live lease that is behind,
        or whose directory is gone.
    unwritable : bool or None
        Whether the directory cannot be written by us. ``True`` after an error
        that is permanent: with ``LOCK_ACQUIRED`` there is no marker then, and
        ``LOCK_HELD`` can come with it as well, from a project that is mounted
        read-only here and open on another host. ``False`` if this attempt has
        written in it, the marker or its temporary file, also if the marker was
        then denied; or beside it, if it is gone. ``None`` if there is no
        telling: the attempt ended in a passing error, or none was made.
    """
    p = self._lock_path(conv_id)
    entry = _order_for(self._order_key(conv_id))
    with _order_lock:
      lease = entry.lease                  # None for one that is being taken
      withheld = (lease is not None and not entry.writing
                  and (lease.behind or lease._compare_due))
      had_directory = entry.held is not None     # what is held was in it
    missing = lease is not None and _is_missing(p.parent)
    withheld = withheld or (missing and had_directory)
    try:
      if missing and lease.unwritable:
        # Only a directory that has to be made depends on the ones above. A look
        # at any other leaves those as their owner wants them.
        self._ensure_root()
      if not withheld:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
      self._log_marker_fault(
        conv_id, "open-marker dir unavailable for %s (%s)", e)
      denied = _permanent_errno(e) or None
      return (LOCK_ACQUIRED if denied else LOCK_UNAVAILABLE), denied
    if withheld:
      denied = None
      if lease.unwritable:
        # In the directory, or beside where a save would make it.
        beside = p.parent if missing else p
        try:
          _unlink_quietly(_write_tmp(beside, "w", lambda fh: None))
          denied = False
        except OSError as e:
          self._log_marker_fault(conv_id, _NOT_PUBLISHED, e)
          denied = _permanent_errno(e) or None
      return (LOCK_HELD if _marker_state(p) in _HELD_STATES
              else _LOCK_WITHHELD), denied
    steal_blocked = False                  # a non-ENOENT steal error occurred
    for _ in range(3):                     # retries after stealing a stale marker
      published = self._publish_marker(p)
      if published is True:
        return LOCK_ACQUIRED, False
      if published is not False:           # an OSError -> couldn't write it
        # A live holder trumps a write error: report HELD, not UNAVAILABLE, so
        # restore-on-unavailable can't restore a held conversation. The recheck
        # read can ITSELF fault (EIO/ESTALE) -- UNREADABLE is inconclusive, so
        # treat it as possibly-held too rather than fire UNAVAILABLE blind.
        denied = (False if isinstance(published, _OnlyTheMarker)
                  else _permanent_errno(published) or None)
        if _marker_state(p) in _HELD_STATES:
          return LOCK_HELD, denied
        self._log_marker_fault(conv_id, _NOT_PUBLISHED, published)
        return (LOCK_ACQUIRED if denied else LOCK_UNAVAILABLE), denied
      # published is False: our temporary file was written, and the marker
      # already exists -- inspect the holder.
      state = _marker_state(p)
      if state == _MARKER_OURS:
        return LOCK_ACQUIRED, False
      if state in _HELD_STATES:
        return LOCK_HELD, False            # held, or a read we couldn't resolve
      if state == _MARKER_ABSENT:
        continue                           # vanished between link and read; retry
      # _MARKER_STALE (dead PID or corrupt): steal atomically. Rename aside so of
      # two racers only the one whose rename succeeds proceeds.
      steal = _unique_tmp(p, "steal.")
      try:
        os.rename(str(p), str(steal))
      except FileNotFoundError:
        continue                           # lost the race; someone moved it
      except OSError:
        steal_blocked = True               # can't rename (AV / perm), not a lock
        continue
      # We renamed something aside. If it turned out NOT stale -- a peer
      # republished a fresh (live) marker in the gap and we stole IT -- put it
      # back and re-loop, which then sees the holder. If that restore itself
      # fails transiently we drop the aside copy: the peer's lock is already off
      # `p` the instant the rename succeeded, so no restore path can fully
      # recover it -- inherent to classify-then-rename without atomic CAS (see
      # the best-effort note in the docstring above); not chased further.
      if _marker_state(steal) != _MARKER_STALE:
        try:
          os.replace(str(steal), str(p))
        except OSError:
          _unlink_quietly(steal)
        continue
      _unlink_quietly(steal)
      continue                             # genuine stale steal; retry publish
    return (LOCK_UNAVAILABLE if steal_blocked else LOCK_HELD), False

  def _log_marker_fault(self, conv_id, text, exc):
    """Log why a marker could not be written, unless the last attempt for this
    owner failed in the same way: every save tries again, and a directory that
    stays unwritable is no news. The error itself names another temporary file
    each time, so it is its number that is compared."""
    entry = _order_for(self._order_key(conv_id))
    fault = (text, exc.errno)
    with _order_lock:
      known = entry.marker_fault == fault
      entry.marker_fault = fault
    if not known:
      self._say("storage: " + text % (conv_id, exc))

  def _publish_marker(self, p):
    """Atomically publish our marker at ``p`` with full content: write it to a
    unique temp, then ``os.link`` the temp onto ``p``. The target never appears
    empty or partial (NFS-safe). Returns ``True`` (published), ``False`` (``p``
    already exists -- someone holds it), or the ``OSError`` if the marker could
    not be written; an ``_OnlyTheMarker`` if the temp could.

    Falls back to ``O_EXCL`` create+write on ANY ``os.link`` error except
    ``FileExistsError`` -- a link-less or hardlink-denying filesystem (SMB/NAS
    EACCES, FAT/exFAT ENOTSUP/EINVAL) where the temp write just succeeded, so
    'nothing to coordinate' would be false. The fallback's own outcome is
    returned."""
    marker = "%d@%s\n" % (os.getpid(), _HOSTNAME)
    tmp = _unique_tmp(p)
    try:
      tmp.write_text(marker, encoding="utf-8")   # open+write+close; errors caught
    except OSError as e:
      _unlink_quietly(tmp)
      return e
    try:
      os.link(str(tmp), str(p))            # atomic create-with-content
      return True
    except FileExistsError:
      return False
    except OSError:                        # link unsupported/denied -> O_EXCL
      published = self._publish_marker_oexcl(p, marker)
      if isinstance(published, OSError):
        return _OnlyTheMarker(
          published.errno, published.strerror, published.filename)
      return published
    finally:
      _unlink_quietly(tmp)                 # the temp is only a staging file

  def _publish_marker_oexcl(self, p, marker):
    """``O_EXCL`` create+write fallback for filesystems that can't (or won't)
    hardlink. Carries the small empty-marker window ``os.link`` avoids, so it is
    used only when ``os.link`` is unsupported. Returns ``True``, ``False`` or
    the ``OSError``, as ``_publish_marker`` does.

    The fd is ALWAYS closed -- no leak even when the write raises, or the
    turn-end retry would walk a full disk to EMFILE and break the very saves the
    lock protects. Ownership caveat: on a failed write the just-created marker is
    still empty, so a racing steal can't be told from our own file; the cleanup
    unlink is accepted as-is on this FAT-tier fallback path."""
    try:
      fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
      return False
    except OSError as e:
      return e
    err = None
    try:
      os.write(fd, marker.encode("utf-8"))
    except OSError as e:
      err = e
    try:
      os.close(fd)                         # always; can also defer ENOSPC/EIO
    except OSError as e:
      err = err or e
    if err is not None:
      _unlink_quietly(p)                   # drop our partial marker (see caveat)
      return err
    return True

  def clear_conversation_lock(self, conv_id):
    """Unconditionally remove this conversation's ``.open`` marker, whoever holds
    it -- the user's explicit 'Unlock', taken knowing the conversation may be
    live in another window. That does not give it two writers. A holder that is
    still alive goes on saving, and puts its marker back with its next save, a
    window with its next poll. If another process takes the conversation before
    that, that one is the writer and the former holder's saves are refused (see
    ``save_snapshot``), and with them its other writes, such as that of the job
    history (see ``write_under``). One that it has begun by then is carried out,
    as is a sub-agent record or an attachment of a turn that still runs there.
    The former holder can get the conversation back when
    the other has gone. If the other saved it, the former holder cannot save
    until it has loaded the conversation again (``Lease.behind``): what it
    adds before that does not reach the disk, and it puts no marker back that
    would keep the other one out. The conversation is left
    LOCK-FREE, and can be deleted; this window locks it only if the user
    switches to it. Best-effort; never raises."""
    _unlink_quietly(self._lock_path(conv_id))

  def is_conversation_locked_by_other(self, conv_id):
    """True if another LIVE process holds this conversation's ``.open`` marker --
    a live local PID, any marker from a different host (whose PID we cannot
    probe), or one we couldn't read (transient fault -- treated as possibly
    held). Our own PID, a dead PID (stale after a crash), a corrupt marker, or no
    marker is NOT a lock."""
    return _marker_state(self._lock_path(conv_id)) in _HELD_STATES

  def own_lock_intact(self, conv_id):
    """True if this conversation's ``.open`` marker exists AND is ours. False
    in a directory that cannot be written, where a lease comes with no marker.
    A holder does not go by this: it asks ``defend_lease``, which also puts a
    marker back that is gone."""
    return _marker_state(self._lock_path(conv_id)) == _MARKER_OURS

  # ---- internal ------------------------------------------------------------

  def _ensure_root(self):
    # 0700 on the root + conversations dir denies other users traversal into
    # every conversation beneath, so the transcripts, the claude_session.jsonl,
    # and attachments are not world-readable on a shared project dir regardless
    # of per-file mode (files are also written 0600 via _atomic_write).
    self.root.mkdir(parents=True, exist_ok=True)
    _restrict(self.root, 0o700)
    convs = self.root / "conversations"
    convs.mkdir(exist_ok=True)
    _restrict(convs, 0o700)

  def sweep_stale_tmp(self):
    """Best-effort, once-per-instance removal of orphaned atomic-write temps.

    ``_atomic_write`` gives each writer a unique ``<name>.<pid>.<uuid>.tmp`` and
    removes its own on failure, but a hard kill (crash / power loss / OOM)
    between ``open`` and ``os.replace`` leaves one behind that nothing reuses --
    so unique names can accumulate across runs. A full-tree ``rglob`` reaps them
    wherever they land -- a conversation dir, or a deeper attachments / subagents
    subdir. Only temps older than ``_TMP_STALE_SECONDS`` are removed, so a
    concurrent writer's in-flight temp is never touched. Never raises --
    housekeeping must not break anything.

    DEFERRED off the save hot path: the walk cost scales with the total stored
    file count, so callers must NOT run it during a save. The GUI schedules it
    once, after the window is up (``ChatWindow.__init__`` via
    ``QTimer.singleShot``), rather than paying an unbounded ``rglob`` inside the
    first save during window construction.
    """
    if self._swept_stale_tmp:
      return
    self._swept_stale_tmp = True
    cutoff = time.time() - _TMP_STALE_SECONDS
    try:
      candidates = list(self.root.rglob("*.tmp"))    # whole tree; see docstring
    except OSError:
      return
    for p in candidates:
      try:
        if p.is_file() and p.stat().st_mtime < cutoff:
          p.unlink()
      except OSError:
        pass

  def _conv_dir(self, conv_id):
    return self.root / "conversations" / _safe_segment(conv_id, "conversation")

  def _order_key(self, conv_id, resolve=True):
    """What a conversation is known by in the tables this process keeps: the
    real path of its directory, so two storage objects, two paths to one
    project, or two spellings of one, meet in one entry.

    The conversations directory is resolved once for this object, by the
    first caller that may touch the filesystem. With ``resolve=False`` nothing
    is resolved and ``None`` comes back until some other call has done it.
    """
    if self._order_root is None and not resolve:
      return None
    return os.path.join(self._real_root(),
                        _safe_segment(conv_id, "conversation"))

  def _real_root(self):
    """The real path of the conversations directory, resolved once (see
    ``_known_root``)."""
    if self._order_root is None:
      self._order_root = _known_root(str(self.root / "conversations"))
    return self._order_root

  def _index_lock(self):
    """The lock over this chat root's index (see the module docstring): one
    for all storage objects on the root. A thread that holds it can take it
    again, as a delete does to refresh the index."""
    root = self._real_root()
    with _order_lock:
      return _index_locks[root]

  def _index_misses_a_directory(self, data):
    """Whether ``conversations/`` holds an entry the cached index neither
    lists nor has recorded as holding no conversation."""
    try:
      names = set(os.listdir(str(self.root / "conversations")))
    except OSError:
      return False
    known = set(data.get("unlisted", []))
    for row in data.get("conversations", []):
      known.add(str(row.get("id", "")).partition(_VIEW_SEP)[0])
    return bool(names - known)

  def _cached_metas(self, data, written):
    """The metadata a cached index lists.

    Parameters
    ----------
    data : dict
        The parsed ``index.json``.
    written : int
        When that file was written (``st_mtime_ns``). Only a conversation
        whose directory changed since then is looked at: if its two files
        disagree, the copy in the messages takes the place of the cached row,
        as it takes the place of ``meta.json`` in ``load``. A row with no
        such directory stays as it is cached, and so does one whose id can
        name none (a conversation that was shared or edited by hand).

    Returns
    -------
    list of ConversationMeta
    """
    from libtbx.utils import Sorry
    metas = []
    for row in data.get("conversations", []):
      if _VIEW_SEP not in str(row["id"]):
        try:
          conv_dir = self._conv_dir(row["id"])
          changed = os.stat(str(conv_dir)).st_mtime_ns >= written
        except (OSError, ValueError, Sorry):
          # ValueError: a name the file system cannot be asked for.
          changed = False
        if changed:
          head = _messages_head(conv_dir)
          try:
            doc = _paired_meta(conv_dir, head)
          except (OSError, ValueError):
            doc = None                 # no telling: the cached row stays
          if doc is not None and doc is head.get("meta"):
            row = doc
      metas.append(_meta_from_dict(row))
    return metas

  def _refresh_index(self):
    """Re-derive the index from on-disk conversations and write it.

    Done as a full rewrite rather than an incremental update; the index
    is small enough that this is simpler.
    """
    with self._index_lock():
      self._ensure_root()
      self._write_index(self._scan_conversation_metas())
      self._index_stale = False

  def _rebuild_index(self):
    with self._index_lock():
      metas = self._scan_conversation_metas()
      if metas:
        try:
          self._ensure_root()
          self._write_index(metas)
          self._index_stale = False
        except OSError as e:
          # The listing is right whether or not it could be cached.
          self._say("storage: index.json could not be written (%s)" % e)
      return metas

  def _write_index(self, metas):
    """Atomically (re)write index.json from the given conversation metas.

    Single index writer shared by _refresh_index (unconditional) and
    _rebuild_index (only when on-disk conversations exist); callers own the
    _ensure_root() precondition, and hold the index lock since before the scan
    that found the metas.
    """
    # Entries of conversations/ that hold no conversation (a marker and
    # nothing else, a stray file) are recorded, so that their presence does
    # not send every later listing back to a full scan.
    listed = set(str(m.id).partition(_VIEW_SEP)[0] for m in metas)
    try:
      names = set(os.listdir(str(self.root / "conversations")))
    except OSError:
      names = set()
    atomic_write_json(self.root / "index.json", {
      "schema_version": _SCHEMA_VERSION,
      "views_generation": _VIEWS_GENERATION,
      "conversations": [_meta_to_dict(m) for m in metas],
      "unlisted": sorted(names - listed),
    })

  def _scan_conversation_metas(self):
    conv_root = self.root / "conversations"
    if not conv_root.exists():
      return []
    out = []
    for conv_dir in sorted(conv_root.iterdir()):
      meta_path = conv_dir / "meta.json"
      try:
        # As load does: a save that was interrupted between its two replaces
        # leaves its metadata in the messages only. After a first save there
        # is no metadata file at all. The messages are opened only for that
        # comparison, so nobody waits for a file that is in use: without it
        # the row is what meta.json says.
        out.append(_meta_from_dict(_paired_meta(
          conv_dir, _messages_head(conv_dir))))
      except (FileNotFoundError, NotADirectoryError):
        continue                       # holds no conversation
      except Exception as e:
        self._say("storage: skipping unreadable %s (%s)" % (meta_path, e))
        # A conversation whose meta is unreadable still gets its subagents
        # listed below: the child transcripts are separate files and are
        # readable on their own, and losing a review because its parent's
        # meta was corrupted would discard the one artifact that cannot be
        # regenerated.
      out.extend(self._scan_subagent_metas(conv_dir))
    return out

  def _scan_subagent_metas(self, conv_dir):
    """Synthesize read-only conversation metas from a parent's subagents/.

    A finished child is a full transcript that nothing else surfaces -- it is
    written under the parent and was, until now, reachable only by reading the
    JSON by hand. Listing it as a conversation costs no duplication: the
    record stays the single copy, and this builds a view of it.

    Derived rather than promoted to a real directory on purpose. There is one
    copy of the data, deleting the parent takes its reviews with it, and
    records written before this existed appear without a migration.
    """
    sub_dir = conv_dir / "subagents"
    if not sub_dir.is_dir():
      return []
    out = []
    for path in sorted(sub_dir.glob("*.json")):
      try:
        record = _subagent_from_dict(_read_json(path))
        out.append(self._subagent_view_meta(conv_dir.name, record))
      except Exception as e:
        self._say("storage: skipping unreadable %s (%s)" % (path, e))
    return out

  def _subagent_view_meta(self, parent_id, record):
    from .subagent import subagent_conversation_title
    return ConversationMeta(
      id=subagent_view_id(parent_id, record.sub_id),
      title=subagent_conversation_title(record),
      profile_name=record.profile_name or "",
      model=record.model or "",
      backend="",
      created_at=record.started_at,
      updated_at=record.finished_at or record.started_at,
      readonly=True,
    )


# ---- snapshot order and ownership --------------------------------------------

class Lease:
  """One owner's hold on a conversation, within this process.

  Made by ``ConversationStorage.acquire_lease`` and handed on only by whoever
  holds it: no call returns the current lease of a conversation, so a writer
  that starts late cannot pick up the next owner's.

  Attributes
  ----------
  conv_id : str
  has_marker : bool
      Whether an ``.open`` marker of ours was published for the lease. A lease
      that came without one gets it from the next save or poll that can write
      it. Stays true if the marker is cleared by an Unlock, or given back by a
      save that finds the lease ``behind``; they put it back, once the lease is
      not behind. Also true for one that was to be taken back, and could not be
      removed.
  unwritable : bool
      The directory could not be written when the lease was taken, and nothing
      was written there since, no save and nothing of a marker. A supported
      case: the program runs and saves nothing. The directory may be well again
      before that shows, so ask ``ConversationStorage.can_write`` before a save
      is left out for this.
  revoked : bool
      Set by ``release_lease``. Nothing is written for a revoked lease.
  behind : bool
      The transcript on disk is not the one this process last loaded or saved:
      another process saved the conversation since, or this one never loaded
      it. A save of this process that raised, and is on disk all the same, is
      its own, unless the conversation was loaded since it raised. Nothing is
      written while the lease is behind, so that an older transcript cannot
      replace a newer one. This is the notice of it, for a holder to look at.
      It is brought up to date by ``acquire_lease``, by ``defend_lease`` and
      the look before another write (``write_refusal``) when they find the
      marker gone or the last comparison could not be made, and by every save,
      also one on a worker's thread; each save decides by its own comparison. A
      lease that is behind and has no marker on disk gets none, except while a
      save of this process is inside its replaces. When that save has replaced
      the messages the lease is not behind: it was found so before. One
      ``ConversationStorage.load`` of the conversation clears it, whatever is on
      disk; the caller goes on with what that returns.
  """

  def __init__(self, conv_id, key, has_marker, unwritable):
    self.conv_id = conv_id
    self._key = key
    self.has_marker = has_marker
    self.unwritable = unwritable
    self.revoked = False
    self.behind = False
    self._compare_due = False          # another look at the files is owed: the
                                       # last one failed, or found another
                                       # transcript which a save of ours was
                                       # replacing just then
    self._on_trial = False             # our marker may be on disk, and it is
                                       # not settled that it may stay
    self._loads_next = False           # it was behind when it was taken, and
                                       # nothing was loaded or saved since; a
                                       # refused save leaves its marker alone


class Holder:
  """What the owner of a conversation hands to whoever writes another file in
  its directory, such as the job history: the right to write it, for as long as
  that owner has the conversation.

  Made by ``ConversationStorage.holder``. The writer keeps it, and makes every
  write through it, on any thread. It need not know who owns the conversation,
  or whether anybody does: a write that may not be made is not made, and the
  writer is told.

  It goes by one lease, the first live one of its conversation that its owner
  has shown it. The owner is asked as the holder is made, and after that at each
  look and each write until it has shown one. When that lease is given back
  every write is refused, for good: also if the same owner takes the
  conversation again, for what the writer knows is from before. So whoever takes
  a conversation gives its writers new holders. Before the owner has shown a
  lease every write is refused as well. A lease of another conversation, and one
  that was given back already, count as none.

  A holder that is made before its owner has a lease, and is not asked for as
  long as the owner has it, has not been shown that one. It goes by the next
  lease of the conversation that it is shown, and so writes for the next owner
  what its writer knows from before. Make it once the lease is there, or ask
  ``refusal()`` once when it is.

  Attributes
  ----------
  conv_id : str
  """

  def __init__(self, storage, conv_id, lease_of):
    self.conv_id = conv_id
    self._storage = storage
    self._lease_of = lease_of
    self._lease = None
    self._its_lease()

  def write(self, what, write):
    """Make one write for the owner, or refuse it; see
    ``ConversationStorage.write_under``, also for a directory that is not there.
    Two writes can run at once, and be over in any order, through one holder or
    through two: a writer that replaces its file as a whole keeps its own in
    order.

    Parameters
    ----------
    what : str
        What is written, for the log: ``"the job history"``.
    write : callable
        ``write()`` makes the write. It is called once, on this thread, or not
        at all.

    Returns
    -------
    str
        ``SAVE_WRITTEN``, or a ``SaveRefused`` with the ``reason``. The log has
        a line for each refusal.

    Raises
    ------
    BaseException
        Whatever ``write()`` raises.
    """
    return self._storage._write_under(
      self.conv_id, self._its_lease(), what, write)

  def refusal(self):
    """Whether a write would be refused now: ``None``, or the ``SaveRefused``
    that it would get. See ``ConversationStorage.write_refusal``. Like a write,
    this has the owner show its lease, if it has shown none so far."""
    return self._storage.write_refusal(self._its_lease())

  def _its_lease(self):
    """The lease this goes by, or ``None`` as long as it was shown none."""
    if self._lease is None and self._lease_of is not None:
      shown = self._lease_of()
      if shown is not None \
         and shown._key == self._storage._order_key(self.conv_id):
        with _order_lock:
          # Another thread can have been shown one meanwhile.
          if self._lease is None and not shown.revoked:
            self._lease = shown
    return self._lease


#: How many of the last saves whose replace raised are remembered as ours. On a
#: disk that goes on failing a long run would collect them without end. One that
#: is older counts as another process's if a server still carries it out: the
#: lease is behind then, and nothing is written over.
_RAISED_KEPT = 100


class _ConversationOrder:
  """What this process knows about one conversation: the order of its saves
  and who owns it."""

  def __init__(self):
    self.issued = 0                    # the last number handed out
    self.published = 0                 # the last number a save was let through
    self.floor = 0                     # the lowest number still accepted
    self.written = 0                   # the newest number wholly on disk
    self.base = 0                      # number on disk less the one issued here
    self.held = None                   # _Stamp of the messages we last loaded
                                       # or saved; None: neither so far
    self.replacing = None              # _Stamp of the save of ours that is
                                       # inside its replace of the messages
    self.raised = collections.deque(maxlen=_RAISED_KEPT)
                                       # _Stamps of saves of ours whose replace
                                       # of the messages raised. They may be on
                                       # disk, or get there yet. A load takes
                                       # them out: what they were to write is in
                                       # memory no longer
    self.loads = 0                     # loads that have set ``held``
    self.own_writes = 0                # files our saves have replaced
    self.write_lock = threading.Lock()
    self.marker_lock = threading.Lock()
    self.lease = None                  # the one live lease, or None
    self.claim = None                  # "acquiring" / "releasing": nobody else
    self.writing = 0                   # saves between their check and the end
    self.ended = 0                     # saves that have come to that end
    self.other_writes = 0              # writes of other files, and a removal
                                       # by the holder, that are being made
    self.publishing = 0                # attempts at the live lease's marker
    self.marker_due = False            # a release left the marker to the last
                                       # that is ``in_progress``
    self.marker_fault = None           # how the last attempt failed, if it did

  def in_progress(self):
    """Whether anything is being made that a lease was presented for, or an
    attempt at its marker: the marker stays until that is over. Under the order
    lock."""
    return bool(self.writing or self.other_writes or self.publishing)

  def is_ours(self, on_disk):
    """Whether the transcript with this ``_Stamp`` is the one this process
    holds, or one that it attempted to save. Under the order lock.

    A stamp with no token is compared by its number with the one we hold.
    None of the attempts can be meant by it: those have a token.
    """
    if on_disk.token is None:
      return self.held is not None and on_disk.number == self.held.number
    return on_disk == self.held or self.tried_to_save(on_disk)

  def tried_to_save(self, stamp):
    """Whether this is the stamp of a save of ours that may be on disk and was
    not reported to be: it is inside its replace of the messages, or that has
    raised. Under the order lock."""
    return stamp is not None and (
      stamp == self.replacing or stamp in self.raised)

  def forget_raised(self, stamps):
    """These are no saves of ours any more, if they are on disk later. Under
    the order lock."""
    kept = [stamp for stamp in self.raised if stamp not in stamps]
    self.raised.clear()
    self.raised.extend(kept)


# The order lock. It covers every _ConversationOrder's numbers and lease and the
# two tables themselves, and is never held across file I/O.
_order_lock = threading.Lock()
_orders = {}                           # order key -> _ConversationOrder
_index_locks = {}                      # _known_root -> index lock


def _order_for(key):
  with _order_lock:
    entry = _orders.get(key)
    if entry is None:
      entry = _orders[key] = _ConversationOrder()
    return entry


def _take_marker_due(entry):
  """Whether the marker that a release left is the caller's to remove, now that
  its save, its write of another file or its attempt at the marker has ended.
  Under the order lock; it is asked once and answered once."""
  due = entry.marker_due and not entry.in_progress()
  if due:
    entry.marker_due = False
  return due


def _tells_nothing_new(lease, marker):
  """Whether what is known of a live lease, and of the transcript on disk,
  stands as far as the conversation's marker goes, which was just found to be
  ``marker``: it is ours and may stay, so nobody else has had the conversation;
  or it cannot be read, which says nothing."""
  return marker == _MARKER_UNREADABLE or (
    marker == _MARKER_OURS and lease.has_marker and not lease._on_trial)


class _OnlyTheMarker(OSError):
  """Why an ``.open`` marker could not be written in a directory where its
  temporary file just was: that directory can be written."""


class SaveRefused(str):
  """``SAVE_REFUSED`` as ``save_snapshot`` and ``write_under`` return it, and
  ``write_refusal``: equal to the constant, and it says why.

  Attributes
  ----------
  reason : str
      Why nothing was written, for the user. To follow "not saved: ", so with
      no capital and no full stop. What to do about it depends on the program
      that reads it, and is not said.
  passing : bool
      Whether it says nothing of who has the conversation: the marker, or the
      files, could not be read to tell. That can be over the next moment, as
      with any fault of a disk, so the same write may be tried again soon. Any
      other refusal stays until somebody does something: whoever has the
      conversation leaves, or it is loaded again. So does one for a marker that
      cannot be read if the lease is known to be ``behind``. ``_refusal``
      decides it.
  """

  def __new__(cls, reason, passing=False):
    self = super().__new__(cls, SAVE_REFUSED)
    self.reason = reason
    self.passing = passing
    return self


# Reasons for the user (SaveRefused.reason) that are used in more than one
# place, or beside _refusal. The log has no line for the last two, a save that
# others overtook: mostly that is an autosave, and its turn has ended.
_SAVED_ELSEWHERE = ("another phenix.agent saved this conversation since it was "
                    "opened here")
_NEWER_FAILED = "a newer save of the conversation from this session has failed"
_ENDED_LATER = ("another turn of the conversation ended after this one, and is "
                "not on disk either")


def _no_lease(lease):
  """Why a save, or another write, with no live lease on the conversation is
  refused; see ``_refusal``."""
  if lease is None:
    return ("presented no lease",
            SaveRefused("this session does not hold the conversation"))
  return ("presented a lease that is no longer the conversation's",
          SaveRefused("this session no longer holds the conversation"))


def _refusal(entry, lease, marker, behind):
  """Why a save that presents ``lease`` may not be made, or another write to the
  conversation's directory, or ``None``. Under the order lock.

  Returns what the log says of the save or the write, and the ``SaveRefused``
  that the writer gets. This is where it is decided whether that is a passing
  one (``SaveRefused.passing``): exactly if the marker, or the files, cannot be
  read, and it is not known that the lease is behind.

  Parameters
  ----------
  entry : _ConversationOrder
  lease : Lease
  marker : str
      What ``_marker_state`` said of the conversation's marker just now.
  behind : bool or None
      What ``_compare_with_disk`` answered to this save before that, or to the
      look of another write after it. ``lease.behind`` for a look that had no
      need to compare.
  """
  if entry.lease is not lease:
    return _no_lease(lease)
  if marker == _MARKER_LIVE:
    return ("came while another live process holds the conversation",
            SaveRefused(
              "%s, and still has it open" % _SAVED_ELSEWHERE if behind else
              "the conversation is open in another phenix.agent, and only that "
              "one can save it"))
  if marker in _HELD_STATES:
    return ("came while the conversation's marker cannot be read",
            SaveRefused(
              "the conversation's lock file (.open) cannot be read, so another "
              "phenix.agent may have it open", passing=not behind))
  if behind is None:
    return ("came while the conversation's files cannot be read, and another "
            "process may have saved it",
            SaveRefused(
              "the conversation's files cannot be read, so another "
              "phenix.agent may have saved it", passing=True))
  if behind:
    return ("came after another process saved the conversation, which has to "
            "be loaded again first", SaveRefused(_SAVED_ELSEWHERE))
  return None


def _known_root(path):
  """The one name a ``conversations`` directory has in this process's tables:
  its real path, in the spelling that came first.

  A file system may take two spellings for one directory, in upper and lower
  case or in two Unicode forms, and ``realpath`` keeps the one it was given.
  So a path that differs from a known one in no more than that is asked
  whether it is the same directory. One that does not exist yet has only its
  own spelling. On Windows ``normcase`` has made one name of two that differ
  in case, before anything is asked.
  """
  root = os.path.normcase(os.path.realpath(path))
  with _order_lock:
    alike = [] if root in _index_locks else [
      known for known in _index_locks if _folded(known) == _folded(root)]
  for known in alike:
    try:
      if os.path.samefile(known, root):
        return known
    except OSError:
      pass
  with _order_lock:
    _index_locks.setdefault(root, threading.RLock())
  return root


def _folded(path):
  return unicodedata.normalize("NFC", path.casefold())


def _paired_meta(conv_dir, messages_doc):
  """The metadata document that belongs to a ``messages.json``: the one of
  ``meta.json``, or the copy in the messages.

  ``meta.json`` counts when it is of the same save (see ``_same_save``), or
  when the messages carry no copy (files written before the pair existed).
  Otherwise the save that wrote the messages was interrupted before it replaced
  ``meta.json``, or never wrote one, or another save has replaced it since the
  messages were read. The file is read once, and what is returned is what was
  compared.

  Parameters
  ----------
  conv_dir : pathlib.Path
  messages_doc : dict
      ``messages.json``, or as much of it as ``_messages_head`` reads.

  Returns
  -------
  dict
      The very object ``messages_doc["meta"]`` where the copy counts.

  Raises
  ------
  OSError, ValueError
      If there is a ``meta.json`` that cannot be read, or neither it nor a
      copy.
  """
  copy = messages_doc.get("meta") if isinstance(messages_doc, dict) else None
  if not isinstance(copy, dict):
    copy = None
  try:
    meta_doc = _read_json(conv_dir / "meta.json")
  except FileNotFoundError:
    if copy is None:
      raise
    return copy
  if copy is None or (isinstance(meta_doc, dict)
                      and _same_save(_stamp_of(meta_doc),
                                     _stamp_of(messages_doc))):
    return meta_doc
  return copy


#: Which save a document is of: its snapshot number, and the token made for that
#: save alone. The token is None in a document from before there were tokens.
_Stamp = collections.namedtuple("_Stamp", "number token")


def _stamp_of(doc):
  token = doc.get("snapshot_token") if isinstance(doc, dict) else None
  return _Stamp(_number_of(doc),
                token if token and isinstance(token, str) else None)


def _same_save(a, b):
  """Whether two files of one directory are of one save: by the token if both
  have one, else by the number."""
  if a.token is None or b.token is None:
    return a.number == b.number
  return a.token == b.token


def _number_of(doc):
  """The snapshot number a document carries; 0 for one from before there
  were numbers, and for a number that is no finite integer."""
  number = doc.get("snapshot") if isinstance(doc, dict) else None
  if isinstance(number, float) and number.is_integer():
    return int(number)
  if isinstance(number, int) and not isinstance(number, bool):
    return number
  return 0


def _transcript_on_disk(conv_dir, retry):
  """Which transcript is on disk, by its stamp.

  Returns
  -------
  on_disk : _Stamp or None
      That of ``messages.json``, or that of ``meta.json`` where the messages
      are there and cannot be opened or read. ``None`` for no transcript:
      there is no ``messages.json``, or it is no JSON, which nobody can load
      and a save may write over.
  highest : int
      The higher one of the two files' numbers.

  Raises
  ------
  OSError
      If the messages cannot be opened or read, and ``meta.json`` does not
      tell.
  """
  try:
    of_meta = _stamp_in(conv_dir / "meta.json", json.load, retry)
  except (OSError, ValueError):
    of_meta = None
  try:
    on_disk = _stamp_in(
      conv_dir / "messages.json", _parse_messages_head, retry)
  except ValueError:
    on_disk = None
  except OSError:
    if of_meta is None:
      raise
    on_disk = of_meta
  return on_disk, max(
    [0] + [stamp.number for stamp in (on_disk, of_meta) if stamp is not None])


def _is_damaged(path):
  """Whether a ``messages.json`` opens and is no JSON. Its head, which has the
  stamp, can be whole where the rest is cut off. The file is read to its end,
  so this is asked only of a transcript that is not ours."""
  try:
    _read_json(path, retry=False)
  except ValueError:
    return True
  except OSError:
    pass                               # no telling
  return False


def _stamp_in(path, parse, retry):
  """The stamp in one file; ``None`` if there is no such file."""
  try:
    return _stamp_of(_read_json(path, parse=parse, retry=retry))
  except FileNotFoundError:
    return None


def _messages_head(conv_dir):
  """What ``messages.json`` says before its list of messages, for a listing:
  the stamp and the copy of the metadata. An empty dict if there is
  no such file or it cannot be read just now."""
  try:
    return _read_json(conv_dir / "messages.json", parse=_parse_messages_head,
                      retry=False)
  except (OSError, ValueError):
    return {}


#: How ``json`` writes the key of the list. Inside a string its quotes would be
#: escaped, so no title or summary can contain this text.
_MESSAGES_KEY = '"messages":'


def _parse_messages_head(fh):
  """Parse a ``messages.json`` up to its list of messages.

  A listing compares the two files of every conversation, and the messages
  can be many megabytes. ``save_snapshot`` puts the stamp and the copy in
  front of them. A document in another order is parsed whole."""
  text = ""
  end = -1
  while end < 0:
    chunk = fh.read(8192)
    if not chunk:
      break
    searched = max(0, len(text) - len(_MESSAGES_KEY))
    text += chunk
    end = text.find(_MESSAGES_KEY, searched)
  head = text[:max(end, 0)].rstrip()
  if head.endswith(","):
    try:
      return json.loads(head[:-1] + "}")
    except ValueError:
      pass
  return json.loads(text + fh.read())


# ---- read-only subagent views ----------------------------------------------

#: Joins a parent conversation id to a subagent id to address a child's
#: transcript. Chosen because it cannot occur in either half (both are hex-ish
#: ids) and because it is not a path separator -- these ids are never joined
#: into a path, and `_safe_segment` would reject one that tried.
_VIEW_SEP = "~"


def subagent_view_id(parent_id, sub_id):
  """Address a child transcript as a conversation id."""
  return "%s%s%s" % (parent_id, _VIEW_SEP, sub_id)


def split_subagent_view_id(conv_id):
  """Split a subagent view id, or return ``None`` for an ordinary id.

  Self-describing on purpose: ``load`` decides what a conversation id refers
  to from the id alone, with no index lookup, so a stale or corrupt index
  cannot make a child transcript unopenable.
  """
  raw = str(conv_id)
  if raw.count(_VIEW_SEP) != 1:
    return None
  parent_id, _, sub_id = raw.partition(_VIEW_SEP)
  if not parent_id or not sub_id:
    return None
  return parent_id, sub_id


# ---- serialization helpers -------------------------------------------------

def _safe_segment(value, kind):
  """Validate an externally-supplied identifier before joining it into a path.

  Conversation ids, attachment sha256s and subagent ids are normally
  uuids / hex, but they reach storage from on-disk conversation files that
  may have been shared or hand-edited. Rejecting empty / ``.`` / ``..`` /
  path separators / drive markers / absolute paths keeps a crafted id from
  escaping the chat root (``pathlib`` resolves ``..`` and drops the left
  operand entirely when the right operand is absolute).

  Parameters
  ----------
  value : str
      Identifier to validate (a conversation id, attachment sha256, or
      subagent id).
  kind : str
      Human-readable category used in the error message, e.g.
      ``"conversation"``, ``"attachment"``, or ``"subagent"``.

  Returns
  -------
  str
      ``str(value)`` unchanged, once validated as a single safe path
      segment.

  Raises
  ------
  libtbx.utils.Sorry
      If ``value`` is empty, ``.`` / ``..``, absolute, or contains a path
      separator, drive marker, or embedded NUL byte.
  """
  s = str(value)
  if (not s or s in (".", "..")
      or "/" in s or "\\" in s or ":" in s or "\x00" in s
      or os.path.isabs(s) or s != os.path.basename(s)):
    from libtbx.utils import Sorry
    raise Sorry("Unsafe %s identifier: %r" % (kind, value))
  return s


def _read_json(path, parse=json.load, retry=True):
  """Read and parse a JSON file, with ``parse(handle)``.

  On Windows, unless ``retry`` is false, the ``open`` is retried through a
  transient ``PermissionError`` (ERROR_ACCESS_DENIED): a concurrent writer's
  ``os.replace`` -- the atomic-write final step -- briefly holds the target, so a
  reader that opens in that window fails, the mirror image of the
  ``_atomic_replace`` write-side sharing violation (another phenix.agent process
  saving, or the worker's autosave racing a ``load`` / sidebar scan). A short
  bounded backoff (up to ``_REPLACE_RETRY_SECONDS``) wins the gap; a genuinely
  unreadable path (a real EACCES / read-only tree) still surfaces once the
  deadline passes, so ``load``'s corrupt-file contract is unchanged. POSIX
  ``os.replace`` swaps atomically with no such window, so POSIX reads once (a
  POSIX EACCES is a real permission error)."""
  if os.name != "nt" or not retry:
    with open(path, encoding="utf-8") as fh:
      return parse(fh)
  delay = 0.001
  deadline = time.monotonic() + _REPLACE_RETRY_SECONDS
  while True:
    try:
      with open(path, encoding="utf-8") as fh:
        return parse(fh)
    except PermissionError:
      if time.monotonic() >= deadline:
        raise
      time.sleep(delay)
      delay = min(delay * 2, 0.05)


_HOSTNAME = socket.gethostname() or "localhost"

# PIDs at/above this are implausible; a marker naming one is treated as garbage
# and never handed to os.kill (which would raise OverflowError) / ctypes.
_MAX_PID = 2 ** 31

# acquire_lease outcomes -- three-way so callers can distinguish
# "held by another" from "couldn't write the marker" (disk full / storage error,
# a stale lock that couldn't be cleared, or a marker that is denied where other
# files can be written). A read-only dir maps to LOCK_ACQUIRED (nothing to
# coordinate), NOT LOCK_UNAVAILABLE.
LOCK_ACQUIRED = "acquired"
LOCK_HELD = "held"
LOCK_UNAVAILABLE = "unavailable"

# What _take_marker says to _restore_marker of a live lease that gets no marker,
# because it is behind or its directory is gone. No caller outside is told this.
_LOCK_WITHHELD = "withheld"

# The log's words for a marker that could not be written (_log_marker_fault).
_NOT_PUBLISHED = "could not publish open marker for %s (%s)"

# What became of one save, or of a write of another file (WRITTEN or REFUSED).
# WRITTEN: both files were replaced, or the write was made. SUPERSEDED:
# nothing was written, and nothing is lost, because a snapshot at least as new
# is on disk. REFUSED: nothing was written, for want of the right to write --
# the writer holds no live lease on the conversation, another live process
# holds its marker, one has saved it since it was loaded here, or the marker or
# the files cannot be read to tell -- or because its number is below the floor
# (its turn has closed, or its lease was revoked) or below that of a newer save
# that failed, and nothing newer is on disk. A refusal comes as a SaveRefused.
SAVE_WRITTEN = "written"
SAVE_SUPERSEDED = "superseded"
SAVE_REFUSED = "refused"

# _marker_state classifications -- the single source of truth for
# acquire / is-locked / release, so the policy can't drift across copies.
_MARKER_ABSENT = "absent"
_MARKER_OURS = "ours"
_MARKER_LIVE = "live"
_MARKER_STALE = "stale"
_MARKER_UNREADABLE = "unreadable"         # present but a transient read fault
# States meaning "don't touch this conversation" -- a live holder, or a marker
# we couldn't read (inconclusive -> possibly held). Centralized so the places
# that decide on it (_take_marker twice, the check of a save at its replace,
# is_conversation_locked_by_other) can't drift.
_HELD_STATES = frozenset((_MARKER_LIVE, _MARKER_UNREADABLE))


def _parse_marker(raw):
  """Parse a stripped ``.open`` marker string into ``(pid, host)``, or
  ``(None, None)`` if malformed or an implausible PID. New markers are
  ``<pid>@<hostname>``; a legacy bare ``<pid>`` parses to ``(pid, None)`` -- host
  unknown, treated as the local host by callers."""
  pid_str, sep, host = raw.partition("@")
  try:
    pid = int(pid_str)
  except ValueError:
    return (None, None)
  if not 0 < pid < _MAX_PID:               # implausible -> garbage, not a PID
    return (None, None)
  return (pid, host if sep else None)


def _is_missing(path):
  """Whether there is nothing at ``path``. An error that says something else
  is no answer, and gives ``False``."""
  try:
    os.stat(str(path))
  except FileNotFoundError:
    return True
  except OSError:
    pass
  return False


def _unlink_quietly(path):
  """Best-effort unlink; ignores a missing / undeletable file."""
  try:
    os.unlink(str(path))
  except OSError:
    pass


def _remove_directory(path):
  """Remove a conversation's directory with what is in it, its marker last: as
  long as that is there, no other process opens what is left. A file that is
  gone when its turn comes is no error."""
  import shutil
  with os.scandir(str(path)) as found:
    entries = [entry for entry in found if entry.name != ".open"]
  for entry in entries:
    if entry.is_dir(follow_symlinks=False):
      shutil.rmtree(entry.path)
    else:
      try:
        os.unlink(entry.path)
      except FileNotFoundError:
        pass
  shutil.rmtree(path)                  # the marker, and what came meanwhile


def _unique_tmp(p, infix=""):
  """A unique sibling temp path for ``p`` that ENDS in ``.tmp`` so the stale-temp
  sweeper (``rglob('*.tmp')``) reaps crash-orphans. ``infix`` tags the kind
  (e.g. ``"steal."``). Centralized so the .tmp-suffix invariant can't be broken
  by editing one copy."""
  return p.with_name(".open.%s%d.%s.tmp"
                     % (infix, os.getpid(), uuid.uuid4().hex))


def _marker_state(path):
  """Classify a conversation's ``.open`` marker in a SINGLE read -- the one source
  of truth for acquire / is-locked / release, so the three can't drift.

  Returns ``_MARKER_ABSENT`` (no marker), ``_MARKER_OURS`` (this process),
  ``_MARKER_LIVE`` (a live local PID, or any marker from a different host whose
  PID we cannot probe), ``_MARKER_STALE`` (a dead local PID, or a corrupt body),
  or ``_MARKER_UNREADABLE`` (present but a TRANSIENT read fault -- EIO/ESTALE on
  a network mount; see _transient_errno). ``FileNotFoundError`` alone is ABSENT
  -- no second ``exists()`` probe, so a marker published in the gap isn't misread
  as STALE and stolen. UNREADABLE is INCONCLUSIVE: callers stay conservative
  (treat as possibly-held) rather than steal or clobber a marker that might be a
  live holder. A STRUCTURAL read error (EISDIR -- ``.open`` is a directory --
  ENOTDIR, ...) is NOT inconclusive: it maps to STALE so the stray is renamed
  aside and recovered, never a permanent phantom lock.

  Atomic publish (``os.link``) means our markers never appear empty or partial.
  A KNOWN residual: an older-release peer on a shared mount still uses
  create-then-write, so its momentary 0-byte marker classifies STALE and could
  be stolen -- documented rather than guarded, since round-4 showed clock-based
  grace windows are NFS-skew-fragile."""
  try:
    raw = path.read_text(encoding="utf-8").strip()
  except FileNotFoundError:
    return _MARKER_ABSENT
  except ValueError:                       # non-UTF-8 decode -> genuinely corrupt
    return _MARKER_STALE
  except OSError as e:                      # read fault: transient vs structural
    return _MARKER_UNREADABLE if _transient_errno(e) else _MARKER_STALE
  pid, host = _parse_marker(raw)
  if pid is None:                          # present but malformed -> corrupt
    return _MARKER_STALE
  if pid == os.getpid() and host in (None, _HOSTNAME):
    return _MARKER_OURS
  if host is not None and host != _HOSTNAME:
    return _MARKER_LIVE                    # another host: can't probe, assume alive
  return _MARKER_LIVE if _pid_alive(pid) else _MARKER_STALE


def _transient_errno(e):
  """True if an OSError READING the ``.open`` marker is a genuinely transient /
  inconclusive fault (a flaky network mount) -- so the marker is treated as
  possibly-held (UNREADABLE) rather than stolen. A STRUCTURAL error (EISDIR --
  ``.open`` is a directory from a botched sync; ENOTDIR; ...) is NOT transient: it
  maps to STALE so the stray can be renamed aside and recovered
  in-app. An ALLOW-list, mirroring _permanent_errno on the write
  side."""
  transient = {errno.EIO, errno.EAGAIN, errno.EINTR, errno.EBUSY}
  for name in ("ESTALE", "ETIMEDOUT", "EWOULDBLOCK", "ENETUNREACH",
               "EHOSTUNREACH", "ECONNRESET", "EREMOTEIO", "ENOLINK"):
    code = getattr(errno, name, None)
    if code is not None:
      transient.add(code)
  return e.errno in transient


def _permanent_errno(e):
  """True if an OSError writing the ``.open`` marker is a PERMANENT 'nothing to
  coordinate' condition -- a read-only tree, a permission denial, or a stray file
  where the dir should be. An ALLOW-list (not a deny-list), so an unlisted or
  transient error (ENOSPC/EIO/ESTALE/EMFILE/...) is NOT treated as permanent:
  acquire then reports LOCK_UNAVAILABLE (proceed with a warning) instead of
  silently claiming the lock and letting two writers through once the mount
  recovers."""
  permanent = (errno.EROFS, errno.EACCES, errno.EPERM,
               errno.EEXIST, errno.ENOTDIR)
  return e.errno in permanent


def _pid_alive(pid):
  """Best-effort liveness check for a PID **on this host**.

  POSIX uses ``os.kill(pid, 0)``. Windows must NOT: there ``os.kill`` maps to
  ``TerminateProcess`` and would kill the target, so a non-destructive
  ``OpenProcess`` probe is used instead. On any other platform, and whenever the
  check is inconclusive, the PID is treated as alive -- the conservative choice,
  since a false 'dead' risks two sessions clobbering one conversation whereas a
  false 'alive' only keeps a conversation locked a while longer."""
  if pid is None or pid <= 0:
    return False
  if os.name == "posix":
    try:
      os.kill(pid, 0)
    except ProcessLookupError:
      return False
    except (OSError, OverflowError, ValueError):
      return True                          # e.g. EPERM: alive, another user
    return True
  if os.name == "nt":
    return _pid_alive_windows(pid)
  return True                              # unknown platform: assume alive


def _pid_alive_windows(pid):
  """Non-destructive Windows liveness probe (never ``os.kill``, which there
  would ``TerminateProcess``). Opens the process with minimal rights; if that
  fails, distinguishes a genuinely dead PID (``OpenProcess`` sets
  ``ERROR_INVALID_PARAMETER``) from one we simply may not open
  (``ERROR_ACCESS_DENIED`` and anything else -> alive), so a crashed session's
  marker is recoverable instead of a permanent lockout.

  Uses a PRIVATE ``WinDLL(use_last_error=True)`` so ``get_last_error()`` is
  reliable and the shared ``ctypes.windll`` cache is not mutated by the
  ``argtypes`` assignments below."""
  try:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
  except Exception:
    return True
  ERROR_INVALID_PARAMETER = 87
  PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
  SYNCHRONIZE = 0x00100000
  STILL_ACTIVE = 259
  WAIT_TIMEOUT = 0x00000102
  k32.OpenProcess.restype = wintypes.HANDLE
  k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
  k32.GetExitCodeProcess.restype = wintypes.BOOL
  k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE,
                                     ctypes.POINTER(wintypes.DWORD)]
  k32.WaitForSingleObject.restype = wintypes.DWORD
  k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
  k32.CloseHandle.restype = wintypes.BOOL
  k32.CloseHandle.argtypes = [wintypes.HANDLE]
  handle = k32.OpenProcess(
    PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
  if not handle:
    # No such PID -> ERROR_INVALID_PARAMETER means dead; anything else (e.g.
    # ERROR_ACCESS_DENIED) means it exists but we can't query it -> alive.
    return ctypes.get_last_error() != ERROR_INVALID_PARAMETER
  try:
    code = wintypes.DWORD()
    if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
      if code.value != STILL_ACTIVE:
        return False                       # a real exit code -> dead
      # STILL_ACTIVE (259) is ambiguous (a process may exit with 259); confirm
      # with a zero wait -- WAIT_TIMEOUT means still running.
      return k32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
    return True
  finally:
    k32.CloseHandle(handle)


# Longest the final replace retries a Windows sharing violation before giving up.
# On Windows a concurrent reader holding the target open -- another phenix.agent
# process's load() / list_conversations() on the same project -- blocks the
# replace: CPython's open() grants FILE_SHARE_READ|WRITE but NOT
# FILE_SHARE_DELETE, so MoveFileEx can't take the delete access os.replace needs
# and raises PermissionError. The reader's hold is brief (open -> json.load ->
# close), so a short backoff wins the gap. POSIX renames over an open file
# unconditionally, so this never fires there.
_REPLACE_RETRY_SECONDS = 2.0


def _atomic_replace(tmp, path):
  """``os.replace(tmp, path)`` with a bounded retry on a Windows sharing
  violation (see ``_REPLACE_RETRY_SECONDS``). A concurrent reader's handle on
  ``path`` is held only momentarily, so a short exponential backoff almost always
  wins; a genuinely permanent ``PermissionError`` (e.g. a read-only tree) still
  surfaces once the deadline passes, preserving the prior raise-on-failure
  contract.

  POSIX renames over an open target unconditionally, so the sharing violation
  the retry defends against cannot occur there: a ``PermissionError`` on POSIX is
  a PERMANENT condition (a read-only tree / EACCES / EPERM) that will not clear
  in ``_REPLACE_RETRY_SECONDS``. So POSIX takes a fast path that re-raises at
  once -- spinning the retry would only freeze the GUI thread ~2s on every failed
  save before surfacing the same error. The retry is a Windows-only concession."""
  if os.name != "nt":
    os.replace(tmp, path)                    # POSIX: no sharing violation -> fail fast
    return
  delay = 0.001
  deadline = time.monotonic() + _REPLACE_RETRY_SECONDS
  while True:
    try:
      os.replace(tmp, path)
      return
    except PermissionError:
      if time.monotonic() >= deadline:
        raise
      time.sleep(delay)
      delay = min(delay * 2, 0.05)


def _restrict(path, mode):
  """Best-effort tighten permissions (POSIX; a near-no-op on Windows). Chat
  transcripts / session files must not be world-readable on a shared project
  dir. Swallow errors: a perms tweak must never break a save."""
  try:
    os.chmod(str(path), mode)
  except OSError:
    pass


def _write_tmp(path, mode, write_fn):
  """Write a UNIQUE sibling ``.tmp`` of ``path`` via ``write_fn(handle)`` and
  return it, for the caller to replace ``path`` with. The pid+uuid tag means
  two concurrent writers -- two threads, or two phenix.agent processes on the
  same project dir -- never share a temporary file. One that could not be
  written in full is removed."""
  tmp = path.with_suffix(
    path.suffix + ".%d.%s.tmp" % (os.getpid(), uuid.uuid4().hex))
  written = False
  try:
    with open(tmp, mode) as fh:
      write_fn(fh)
    _restrict(tmp, 0o600)          # the rename carries the tightened mode in
    written = True
  finally:
    if not written:
      _unlink_quietly(tmp)
  return tmp


def _write_tmp_json(path, obj):
  return _write_tmp(
    path, "w", lambda fh: json.dump(obj, fh, indent=2, default=_json_default))


def _atomic_write(path, mode, write_fn):
  # Write a temporary sibling, then atomically rename it into place. The
  # replace goes through _atomic_replace so a Windows reader holding the target
  # open only delays the write briefly instead of failing it. If the write (or
  # replace) fails partway, remove the temp file so a mid-write failure cannot
  # leave an orphaned .tmp behind.
  tmp = _write_tmp(path, mode, write_fn)
  replaced = False
  try:
    _atomic_replace(tmp, path)
    replaced = True
  finally:
    if not replaced:
      _unlink_quietly(tmp)


def atomic_write_json(path, obj):
  """Write ``obj`` as the JSON file ``path``, in one piece: whoever reads it
  gets the old file or the new one. As storage writes its own files, and for
  the files that other modules keep beside them.

  The new file is written beside the old one, under a name of its own, and then
  takes its place; on Windows that waits a moment for a reader to be done. Its
  owner alone can read and write it, where the platform has such modes. If this
  raises, nothing is left beside the file, and that is the old one; but a server
  on the network can have made a replace that it reports as failed, and the file
  is the new one then. Nothing here asks who may write: see ``Holder``.

  Parameters
  ----------
  path : str or pathlib.Path
      In a directory that exists.
  obj : object
      What ``json`` can write. A ``datetime`` is written in ISO format.

  Raises
  ------
  OSError
      If the file could not be written or replaced.
  TypeError
      If ``obj`` holds what JSON has no form for.
  """
  _atomic_write(Path(path), "w",
                lambda fh: json.dump(obj, fh, indent=2, default=_json_default))


def _atomic_write_bytes(path, data):
  _atomic_write(path, "wb", lambda fh: fh.write(data))


def _json_default(o):
  if isinstance(o, datetime):
    return o.isoformat()
  # Defense in depth: a single value a backend failed to normalize to a
  # JSON-native form (e.g. a provider SDK's pydantic result object that slipped
  # through) must not make the whole conversation permanently unsaveable.
  # Coerce a pydantic model (mode="json" -> fully JSON-native) instead of
  # raising and losing every turn from here on. A genuinely unknown object
  # still raises, so a real serialization bug is surfaced rather than masked.
  dump = getattr(o, "model_dump", None)
  if callable(dump):
    return dump(mode="json")
  raise TypeError("Not JSON serializable: %r" % o)


def _parse_dt(s):
  if s is None:
    return None
  # fromisoformat handles offset-aware ISO timestamps in 3.11+.
  return datetime.fromisoformat(s)


def _check_schema_version(doc, source):
  """Validate a document's ``schema_version`` against the supported one.

  Currently v1 only (no migrations needed); this is the seam future
  migrations plug into.

  Parameters
  ----------
  doc : dict
      The loaded JSON document. Non-dict values are accepted and skipped.
  source : str
      Path or label of the document, used in the error message.

  Raises
  ------
  libtbx.utils.Sorry
      If ``schema_version`` is from a version this client cannot migrate.
  """
  if not isinstance(doc, dict):
    return
  version = doc.get("schema_version", _SCHEMA_VERSION)
  if version != _SCHEMA_VERSION:
    from libtbx.utils import Sorry
    raise Sorry(
      "%s: schema_version '%s' is not supported by this client "
      "(expected '%s'). Update PhenixAgent or use a compatible version."
      % (source, version, _SCHEMA_VERSION))


def _meta_to_dict(m):
  return {
    "id": m.id,
    "title": m.title,
    "profile_name": m.profile_name,
    "model": m.model,
    "backend": m.backend,
    "created_at": m.created_at,
    "updated_at": m.updated_at,
    "archived": m.archived,
    "pinned": m.pinned,
    "summary": m.summary,
    "agent_session_id": m.agent_session_id,
    "readonly": m.readonly,
    "schema_version": m.schema_version,
  }


def _meta_from_dict(d):
  return ConversationMeta(
    id=d["id"],
    title=d.get("title", ""),
    profile_name=d.get("profile_name", ""),
    model=d.get("model", ""),
    backend=d.get("backend", ""),
    created_at=_parse_dt(d["created_at"]),
    updated_at=_parse_dt(d["updated_at"]),
    archived=d.get("archived", False),
    pinned=d.get("pinned", False),
    summary=d.get("summary", ""),
    agent_session_id=d.get("agent_session_id"),
    readonly=d.get("readonly", False),
    schema_version=d.get("schema_version", _SCHEMA_VERSION),
  )


def _content_block_to_dict(b):
  # Recursively serialize nested ContentBlocks inside tool_result.content.
  data = {}
  for k, v in b.data.items():
    if isinstance(v, list) and v and isinstance(v[0], ContentBlock):
      data[k] = [_content_block_to_dict(inner) for inner in v]
    else:
      data[k] = v
  return {"type": b.type, "data": data}


def _content_block_from_dict(d):
  data = {}
  for k, v in d.get("data", {}).items():
    if isinstance(v, list) and v and isinstance(v[0], dict) and "type" in v[0]:
      data[k] = [_content_block_from_dict(inner) for inner in v]
    else:
      data[k] = v
  return ContentBlock(type=d["type"], data=data)


def _token_usage_from_dict(d):
  """Build a stored ``TokenUsage`` from its persisted dict.

  Reads every field declared on ``TokenUsage`` (the canonical field list),
  so a usage field added there is loaded automatically; absent keys fall
  back to the dataclass defaults. The single read-side counterpart of
  ``TokenUsage`` event ``to_stored()``.
  """
  from dataclasses import fields
  d = d or {}
  return TokenUsage(**{f.name: d[f.name]
                       for f in fields(TokenUsage) if f.name in d})


def persistable_prefix(messages):
  """Return ``messages`` truncated so it never ends in an un-persistable assistant
  tail: an assistant ``tool_use`` with no following ``tool_result``, OR an
  empty-content assistant message.

  Both are transient mid-turn states, never committed ones, and both are a
  non-recoverable provider 400 on the API backends if a crash makes them the
  newest on-disk state:

  - an unanswered ``tool_use`` -- the in-progress assistant right after it
    streamed a ``tool_use`` but before the session dispatched it (the
    orphaned-tool_use hazard ``AgentSession``'s cancel/turn-cap paths guard
    against). A completed turn never legitimately ends here (``run_turn`` always
    appends the answering ``tool_result``).
  - an EMPTY-content assistant -- the placeholder ``run_turn`` appends before it
    yields an error-before-content (an auth give-up, a rate-limit/network drop
    before any delta). Backends reject an empty-content assistant message, so
    persisting it bricks the conversation; a real assistant turn always carries
    content.

  Applied here, in the single choke point ``save`` uses, so EVERY writer -- the
  worker's mid-turn autosave and the GUI-thread turn-end / error / close / rename
  saves alike -- is safe. Returns the input list unchanged when nothing needs
  trimming.
  """
  msgs = messages
  while msgs and getattr(msgs[-1], "role", None) == "assistant" \
      and (not msgs[-1].content
           or any(b.type == "tool_use" for b in msgs[-1].content)):
    msgs = msgs[:-1]
  return msgs


def _message_to_dict(m):
  out = {
    "role": m.role,
    "timestamp": m.timestamp,
    "content": [_content_block_to_dict(b) for b in m.content],
  }
  if m.stop_reason is not None:
    out["stop_reason"] = m.stop_reason
  if m.usage is not None:
    out["usage"] = asdict(m.usage)
  if m.model is not None:
    out["model"] = m.model
  if m.backend is not None:
    out["backend"] = m.backend
  if m.verbose is not None:
    out["verbose"] = m.verbose
  return out


def _message_from_dict(d):
  usage = None
  if "usage" in d and d["usage"] is not None:
    usage = _token_usage_from_dict(d["usage"])
  return Message(
    role=d["role"],
    content=[_content_block_from_dict(b) for b in d.get("content", [])],
    timestamp=_parse_dt(d["timestamp"]),
    stop_reason=d.get("stop_reason"),
    usage=usage,
    model=d.get("model"),
    backend=d.get("backend"),
    # Coerced: a hand-edited non-bool ("no", 1, ...) must load as None
    # (unstamped), not be stored and re-persisted by the next save --
    # cementing junk in a three-state field.
    verbose=(d["verbose"] if isinstance(d.get("verbose"), bool) else None),
  )


def _subagent_to_dict(r):
  return {
    "schema_version": _SCHEMA_VERSION,
    "sub_id": r.sub_id,
    "parent_conversation_id": r.parent_conversation_id,
    "parent_tool_use_id": r.parent_tool_use_id,
    "task": r.task,
    "profile_name": r.profile_name,
    "model": r.model,
    "started_at": r.started_at,
    "finished_at": r.finished_at,
    "final_text": r.final_text,
    "incomplete_reason": r.incomplete_reason,
    "subject_digests": dict(r.subject_digests or {}),
    "token_usage": asdict(r.token_usage),
    "messages": [_message_to_dict(m) for m in r.messages],
  }


def _subagent_from_dict(d):
  return SubagentRecord(
    sub_id=d["sub_id"],
    parent_conversation_id=d.get("parent_conversation_id", ""),
    parent_tool_use_id=d.get("parent_tool_use_id", ""),
    task=d.get("task", ""),
    profile_name=d.get("profile_name", ""),
    model=d.get("model", ""),
    started_at=_parse_dt(d["started_at"]),
    finished_at=_parse_dt(d["finished_at"]),
    final_text=d.get("final_text", ""),
    # Absent in records written before the field existed: those predate the
    # distinction, and "" (complete) is the only reading their prose supports.
    incomplete_reason=d.get("incomplete_reason", ""),
    subject_digests=dict(d.get("subject_digests") or {}),
    token_usage=_token_usage_from_dict(d.get("token_usage", {})),
    messages=[_message_from_dict(m) for m in d.get("messages", [])],
  )

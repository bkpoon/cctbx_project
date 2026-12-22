"""Shared support for the chat tests that save conversations.

Storage saves a conversation only for the holder of its live lease, so a
test takes the lease before it saves, as the program does:
``hold_conversation`` for a conversation the test goes on with, and
``save_and_release`` for one that is only to be found on disk.

Import it by its full name, ``qttbx.regression.chat_test_support``. The
phenix chat tests have a ``chat_test_support`` of their own, which hands
these two on, and some of them have both directories on ``sys.path``.
"""

import contextlib

from libtbx.utils import null_out


def hold_conversation(conversation=None, project_dir=None, storage=None,
                      session=None):
  """Take the lease on a conversation, for a test that goes on to save it.

  Parameters
  ----------
  conversation : Conversation, optional
      The conversation to hold. Not needed with ``session``.
  project_dir : str or pathlib.Path, optional
      The scratch project to build a storage for.
  storage : ConversationStorage, optional
      A storage to use in place of a new one.
  session : AgentSession, optional
      A session that is to save as the owner of its conversation. The lease
      is taken in the session's own storage and set on the session.

  Returns
  -------
  storage : ConversationStorage
  lease : Lease
      What each save presents: ``storage.save(conversation, lease=lease)``.
  """
  if session is not None:
    storage, conversation = session.storage, session.conv
  elif storage is None:
    from qttbx.widgets.chat.agent.storage import ConversationStorage
    storage = ConversationStorage(project_dir, log=null_out())
  status, lease = storage.acquire_lease(conversation.meta.id)
  assert lease is not None, "the conversation is not free: %s" % status
  if session is not None:
    session.lease = lease
  return storage, lease


def save_and_release(storage, conversation, reindex=True):
  """Put a conversation on disk with nobody holding it, as an earlier run of
  the program leaves it.

  Parameters
  ----------
  storage : ConversationStorage
  conversation : Conversation
  reindex : bool, optional
      As for ``ConversationStorage.save``.

  Raises
  ------
  AssertionError
      If the conversation is not free, or storage refused the save.
  Exception
      Whatever the save raises. After a save that failed or was refused the
      lease is released first.
  """
  _storage, lease = hold_conversation(conversation, storage=storage)
  try:
    assert storage.save(conversation, reindex=reindex, lease=lease), \
      "the save was refused"
  finally:
    storage.release_lease(lease)


@contextlib.contextmanager
def held_by_another_process(storage, conv_id):
  """Have another live process hold the marker of a conversation.

  The marker is written over whatever is there, which is the state after an
  Unlock and an acquisition elsewhere. It stays when the block ends, but the
  process it names is gone then.

  Parameters
  ----------
  storage : ConversationStorage
  conv_id : str

  Yields
  ------
  pathlib.Path
      The path of the marker.
  """
  import subprocess
  import sys
  marker = storage.conv_dir(conv_id) / ".open"
  proc = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(120)"],
    stdin=subprocess.DEVNULL)
  try:
    marker.write_text("%d\n" % proc.pid, encoding="utf-8")
    yield marker
  finally:
    proc.kill()
    proc.wait()


_SAVE_ELSEWHERE = """
import sys
from pathlib import Path
from libtbx.utils import null_out
from qttbx.widgets.chat.agent.conversation import ContentBlock, Message, now
from qttbx.widgets.chat.agent.storage import ConversationStorage
project_dir, conv_id, times, text = sys.argv[1:]
storage = ConversationStorage(Path(project_dir), log=null_out())
conv = storage.load(conv_id)
status, lease = storage.acquire_lease(conv_id)
assert lease is not None, status
conv.meta.title = "theirs"
conv.meta.agent_session_id = "their-session"
if text:
  conv.append(Message(role="user", timestamp=now(), content=[
    ContentBlock(type="text", data={"text": text})]))
for _ in range(int(times)):
  assert storage.save(conv, lease=lease)
storage.release_lease(lease)
print("SAVED")
"""


def save_in_another_process(project_dir, conv_id, times=1, text=""):
  """Have a second process take a conversation, save it and give it back.

  It loads the conversation, titles it ``theirs`` with the session id
  ``their-session``, and is gone when this returns.

  Parameters
  ----------
  project_dir : str or pathlib.Path
  conv_id : str
      A conversation on disk that nobody's marker holds.
  times : int, optional
      How often it saves.
  text : str, optional
      A user message it adds before it saves.
  """
  import subprocess
  import sys
  out = subprocess.run(
    [sys.executable, "-c", _SAVE_ELSEWHERE, str(project_dir), conv_id,
     str(times), text],
    capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
  assert "SAVED" in out.stdout, (out.stdout, out.stderr)

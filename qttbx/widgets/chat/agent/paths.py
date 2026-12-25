"""Path resolution for project directory and chat-data root.

The active project directory is where conversations and Phenix job dirs
live; ``.phenix_agent/`` is created lazily on first persistence write so
cwd-as-project doesn't leave a hidden dir behind for chats that never
sent a message.
"""

import os
from pathlib import Path


def _expanded(path):
  """``path`` with a leading ``~`` or ``~user`` replaced by that home directory.

  On POSIX ``~name`` for a name that is no user is left as it is, a file name
  like any other, which is what a shell does. Windows does not look the user
  up: where the current profile directory is named after the user, ``~name``
  is taken for the directory ``name`` beside it, whether or not it exists.
  ``Path.expanduser`` raises where this leaves the path unchanged.

  Parameters
  ----------
  path : str or pathlib.Path

  Returns
  -------
  pathlib.Path
  """
  return Path(os.path.expanduser(str(path)))


def resolve_project_dir(cli_arg=None, embedded_arg=None):
  """Resolve the active project directory.

  Resolution order: the CLI ``--project-dir`` argument, then
  ``embedded_arg``, then the ``PHENIX_PROJECT_DIR`` env var, then the
  current working directory (default — cwd-as-project).

  Parameters
  ----------
  cli_arg : str, optional
      The CLI ``--project-dir`` argument passed by the launcher.
  embedded_arg : str, optional
      A directory passed by an embedding GUI's constructor.

  A leading ``~`` is the user's home directory in all three: ``resolve()``
  alone would make it a directory named ``~`` under the working directory.
  ``~name`` is that user's home directory; see ``_expanded`` for a name that
  is no user.

  Returns
  -------
  pathlib.Path
      The resolved (absolute) active project directory.
  """
  if cli_arg is not None:
    return _expanded(cli_arg).resolve()
  if embedded_arg is not None:
    return _expanded(embedded_arg).resolve()
  env = os.environ.get("PHENIX_PROJECT_DIR")
  if env:
    return _expanded(env).resolve()
  return Path.cwd().resolve()


def chat_root_for(project_dir):
  """Resolve the chat-data root inside a project directory.

  Resolution order: the ``PHENIX_AGENT_HOME`` env var (test/debug
  override), then ``<project_dir>/.phenix_agent/``.

  The directory is NOT created here. Storage code creates it lazily on the
  first persistence write so cwd-as-project doesn't leave a hidden dir
  behind for chats that never sent a message.

  Parameters
  ----------
  project_dir : str or pathlib.Path
      The active project directory.

  Returns
  -------
  pathlib.Path
      The chat-data root (which may not yet exist on disk).
  """
  override = os.environ.get("PHENIX_AGENT_HOME")
  if override:
    return _expanded(override)
  return Path(project_dir) / ".phenix_agent"

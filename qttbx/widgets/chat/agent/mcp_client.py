"""MCP client types, content converters, and ``McpServerConnection``.

The dataclasses live here (not in ``session.py``) so a session that
doesn't use MCP doesn't pull ``fastmcp`` into its import graph; only
the function-scope ``fastmcp`` imports inside ``McpServerConnection``
touch the SDK.
"""

import asyncio
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field

from libtbx.utils import Sorry

from qttbx.widgets.chat.agent.base import ToolSpec
from qttbx.widgets.chat.agent.conversation import ContentBlock

# How far a tool call got that was given up with no result
# (``McpToolResult.cancelled_as``).
NOT_DISPATCHED = "not_dispatched"  # it never entered the client: not sent
UNCERTAIN = "uncertain"            # it did: the server may or may not have it

#: How long, after a Stop, a call that has entered the client may still take to
#: end. Then its worker leaves it.
CANCEL_GRACE_SECONDS = 2.0

# How often a call and the worker that waits for it look whether it was
# stopped.
_POLL_SECONDS = 0.1


def phenix_server_env(project_dir):
  """The PHENIX_* env a phenix-aware MCP server subprocess should receive.

  Centralizes the project/chat-home env so the launcher's claude_agent SDK
  loop and McpServerConnection inject identical values.

  Parameters
  ----------
  project_dir : str or pathlib.Path
      The active project directory.

  Returns
  -------
  dict
      ``{"PHENIX_PROJECT_DIR": ..., "PHENIX_AGENT_HOME": ...}``.
  """
  from qttbx.widgets.chat.agent.paths import chat_root_for
  return {
    "PHENIX_PROJECT_DIR": str(project_dir),
    "PHENIX_AGENT_HOME": str(chat_root_for(project_dir)),
  }


@dataclass
class McpToolItem:
  """One content item from an MCP tool result.

  Which fields are populated depends on ``type``: ``text`` uses ``text``;
  ``image`` uses ``sha256``, ``mime``, and optional ``caption``;
  ``resource`` uses ``uri`` and optional ``text_excerpt``.
  """
  type: str                        # "text" | "image" | "resource"
  text: str = None                 # for text and resource excerpts
  uri: str = None                  # for resource
  sha256: str = None               # for image: populated by the client
                                   # after storing the bytes via storage
  mime: str = None                 # for image
  caption: str = None              # for image (optional)
  text_excerpt: str = None         # for resource (optional short snippet)


@dataclass
class McpToolResult:
  """Result of an MCP tool call: content items plus an error flag.

  ``cancelled_as`` is for a call that has no result because it was given up: on
  a Stop, also when it ended on an error after that; or, with no Stop, because
  the wait for it ran out. It says how far the call got:

  - ``NOT_DISPATCHED``: it never entered the client. No request was sent, and
    none will be.
  - ``UNCERTAIN``: it entered the client. That comes before the request is
    written, so the server may or may not have the call.

  It is ``""`` for every other result. That includes the error of a call that
  failed by itself, such as the client's own time-out, and then says nothing
  about whether the server has the call. The field is for the caller, and no
  part of what the model is told.
  """
  content: list = field(default_factory=list)         # list[McpToolItem]
  is_error: bool = False
  cancelled_as: str = ""


def _said(exc):
  """What ``exc`` says, or the name of its type if it says nothing."""
  text = str(exc)
  return text if text.strip() else type(exc).__name__


def error_result(message, cancelled_as=""):
  """Construct an ``McpToolResult`` flagged as an error.

  The dispatch loop surfaces it as ``tool_result`` content with
  ``is_error=True``.

  Parameters
  ----------
  message : str
      Error text to wrap as the single text item of the result.
  cancelled_as : str, optional
      How far the call got, for one that was given up: ``NOT_DISPATCHED`` or
      ``UNCERTAIN``.

  Returns
  -------
  McpToolResult
      A result with ``is_error=True`` carrying ``message``.
  """
  return McpToolResult(
    content=[McpToolItem(type="text", text=message)],
    is_error=True, cancelled_as=cancelled_as)


class _GivenUp(Exception):
  """A tool call ended with no result because it was given up. Says why."""


class _ToolCall:
  """What the two sides of one tool call share: the worker that waits for it,
  and the operation that runs on the connection's event loop.

  Whether the call enters the client and whether the worker gives it up are
  decided under one lock. So a call given up before it entered never enters,
  and the worker knows which of the two it was.

  Parameters
  ----------
  cancel : CancelToken
      That of the turn. Once it is set the call does not enter the client.
  """

  def __init__(self, cancel):
    self.cancel = cancel
    self._lock = threading.Lock()
    self._entered = False
    self._given_up = False

  @property
  def is_over(self):
    """Whether nobody wants the call any more: the turn was stopped, or the
    worker gave the call up."""
    return self._given_up or self.cancel.is_set()

  def enter(self):
    """Record that the operation is entering the client.

    Raises
    ------
    _GivenUp
        If the call is over. The client must not be entered then.
    """
    with self._lock:
      if self.is_over:
        raise _GivenUp("Cancelled")
      self._entered = True

  def give_up(self):
    """Keep the call from entering the client, if it has not yet.

    Returns
    -------
    str
        How far it got: ``NOT_DISPATCHED``, which is final, or ``UNCERTAIN``.
    """
    with self._lock:
      self._given_up = True
      return UNCERTAIN if self._entered else NOT_DISPATCHED


_BLOCKING_TIMEOUT_MARGIN = 30.0
# Ceiling on a wait_s-derived timeout. The running-jobs skill never drives
# wait_s above ~900; capping keeps an absurd/adversarial value from producing
# an astronomical timeout, with which a call to a server that does not answer
# would hold its worker until the user stops the turn.
_MAX_BLOCKING_WAIT_S = 3600.0


def _effective_timeout(input, base_timeout):
  """Per-call transport timeout, widened for blocking long-poll tools.

  ``phenix_get_status(wait_s=N)`` blocks server-side for up to ``N`` seconds
  on the job's completion event, and the phenix-running-jobs skill drives it
  with ``wait_s`` as high as 900. A fixed ``base_timeout`` (60s) would abort
  that long-poll spuriously -- the call errors out while the job keeps
  running and the model, following its own skill's guidance, just gets a
  failure. So when the input carries a positive finite numeric ``wait_s`` the
  timeout is widened to ``min(wait_s, _MAX_BLOCKING_WAIT_S) + margin``;
  everything else (no/zero/negative/non-finite/non-numeric ``wait_s``) keeps
  the base. The cap keeps an absurd value from producing an astronomical
  timeout downstream.

  Parameters
  ----------
  input : dict or None
      The tool arguments. Only a positive finite numeric ``wait_s`` matters.
  base_timeout : float
      The caller's default per-call timeout.

  Returns
  -------
  float
      ``max(base_timeout, min(wait_s, _MAX_BLOCKING_WAIT_S) + margin)`` for a
      positive finite numeric ``wait_s``; ``base_timeout`` otherwise.
  """
  wait_s = input.get("wait_s") if isinstance(input, dict) else None
  try:
    wait_s = float(wait_s)
  except (TypeError, ValueError):
    return base_timeout
  import math
  if not math.isfinite(wait_s) or wait_s <= 0:
    return base_timeout
  # Capped before the margin is added (see _MAX_BLOCKING_WAIT_S).
  return max(base_timeout,
             min(wait_s, _MAX_BLOCKING_WAIT_S) + _BLOCKING_TIMEOUT_MARGIN)


def _derive_risk(raw):
  """The risk class of an MCP tool, from the hints it was annotated with.

  The hints arrive as an ``mcp`` model or as a plain dict. The model's fields
  are snake_case under camelCase aliases, so it is dumped by alias: a plain
  ``model_dump()`` yields ``read_only_hint``, and reading only
  ``readOnlyHint`` then classes every tool as ``write``. Both spellings are
  read, so a dict in either one, or a model of a version that names its
  fields differently, is classed the same.

  Parameters
  ----------
  raw : object
      The tool as listed by the server; its ``annotations`` may be absent.

  Returns
  -------
  str
      ``"destructive"``, ``"read"`` or ``"write"`` (the default).
  """
  ann = getattr(raw, "annotations", None) or {}
  if not isinstance(ann, dict):
    dump = getattr(ann, "model_dump", None)
    ann = (dump(by_alias=True) if dump is not None else {}) or {}
  if ann.get("destructiveHint") or ann.get("destructive_hint"):
    return "destructive"
  if ann.get("readOnlyHint") or ann.get("read_only_hint"):
    return "read"
  return "write"


def _mcp_item_to_block(item):
  """Translate one MCP content item into a canonical ``ContentBlock``.

  Image bytes were already stored by
  ``McpServerConnection._convert_result``, which populated ``item.sha256``
  -- we just reference it here.

  Parameters
  ----------
  item : McpToolItem
      The MCP content item to translate.

  Returns
  -------
  ContentBlock
      The canonical block; a text block describing the type for
      unsupported content types.
  """
  if item.type == "text":
    return ContentBlock(type="text", data={"text": item.text or ""})
  if item.type == "image":
    return ContentBlock(type="image", data={
      "attachment_sha256": item.sha256,
      "mime": item.mime,
      "caption": item.caption,
    })
  if item.type == "resource":
    excerpt = item.text_excerpt or ""
    return ContentBlock(type="text", data={
      "text": "Resource %s\n%s" % (item.uri, excerpt)})
  return ContentBlock(type="text", data={
    "text": "Unsupported MCP content type: %s" % item.type})


class McpServerConnection:
  """One MCP server subprocess and its tools.

  Lifecycle: ``STOPPED`` -> ``STARTING`` -> ``READY`` -> (``STOPPED`` |
  ``FAILED``). Public surface: ``start()``,
  ``stop()``, ``call_tool(name, input, cancel)``. Tools are exposed as
  ``ToolSpec`` instances after ``start()`` so the ``ToolRegistry`` can
  register them with ``register_mcp_tool``.

  Async-sync bridge: ``fastmcp``'s ``Client`` is async but
  ``AgentSession`` (which calls ``call_tool``) is sync. A dedicated
  daemon thread runs an asyncio event loop; calls are dispatched via
  ``asyncio.run_coroutine_threadsafe``. The caller of a tool can leave before
  its call has ended. The call is the connection's from then on: it is kept
  until it ends, and nobody takes what it ends on.

  Parameters
  ----------
  config : McpServerConfig
      Server entry (name, command, args, env) from the profile.
  project_dir : str or pathlib.Path
      Project directory. Exported to the subprocess as
      ``PHENIX_PROJECT_DIR`` only for phenix-aware servers
      (``config.inject_phenix_env`` True); foreign servers do not see it.
  storage : object
      Attachment store used to persist image content from tool results.
  conv_id : str
      Conversation id under which attachments are stored.
  log : file-like, optional
      Destination for status messages. Defaults to ``sys.stdout``.
  """

  STATE_STOPPED = "stopped"
  STATE_STARTING = "starting"
  STATE_READY = "ready"
  STATE_FAILED = "failed"

  def __init__(self, config, project_dir, storage, conv_id, log=None):
    self.config = config
    self.project_dir = project_dir
    self.storage = storage
    self.conv_id = conv_id
    self.log = log if log is not None else sys.stdout
    self.state = self.STATE_STOPPED
    self.tools = []
    self._risk_by_name = {}
    self._client = None
    self._loop = None
    self._loop_thread = None
    self._in_process_app = None
    self._client_cm = None                            # async context mgr
    self._left_behind = set()          # futures of calls whose worker left

  # ---- public API ----------------------------------------------------------

  def start(self):
    """Spawn the subprocess, list tools, and mark the server ready.

    Uses the injected in-process app instead of a subprocess when one was
    set via ``_inject_in_process_app`` (tests).

    Raises
    ------
    libtbx.utils.Sorry
        On hard start failures (e.g. missing command, connection error).
    """
    self.state = self.STATE_STARTING
    self._start_loop()
    try:
      self._run_async(self._async_start())
      self.state = self.STATE_READY
      print("MCP %s: ready (%d tools)" %
            (self.config.name, len(self.tools)), file=self.log)
    except Sorry:
      self.state = self.STATE_FAILED
      # Close the client BEFORE tearing down the loop. A partial start --
      # __aenter__ connected (spawning the subprocess) but list_tools() then
      # raised -- leaves a live subprocess; _close_client awaits __aexit__ to
      # tell it to exit, and that needs the loop still running. Then tear down
      # the loop thread so a failed start (incl. a _run_async timeout) doesn't
      # leak it; the guarded _stop_loop won't raise even if the thread wedged.
      self._close_client()
      self._stop_loop()
      raise
    except Exception as exc:
      self.state = self.STATE_FAILED
      self._close_client()
      self._stop_loop()
      raise Sorry("MCP %s: start failed: %s" %
                  (self.config.name, exc))

  def stop(self):
    """Close the client, stop the event loop, and mark the server stopped.

    Best-effort: a subprocess that has already exited does not raise.
    """
    self._close_client()
    self._stop_loop()
    self.state = self.STATE_STOPPED

  def _close_client(self):
    """Close the MCP client connection, best-effort.

    Awaits the client's ``__aexit__`` so a spawned subprocess is told to
    exit. Must run BEFORE :meth:`_stop_loop`, which tears down the event
    loop the ``__aexit__`` coroutine runs on. A no-op when no client was
    opened. Never raises: a subprocess that already exited, or a close that
    times out, is swallowed -- the loop teardown reclaims resources either
    way.
    """
    if self._client_cm is None:
      return
    try:
      self._run_async(self._client_cm.__aexit__(None, None, None),
                      timeout=30.0)
    except Exception:
      pass
    self._client_cm = None
    self._client = None

  def call_tool(self, name, input, cancel, timeout=60.0):
    """Invoke an MCP tool and return its converted result.

    On failure (server down, tool raised, cancel) the result has
    ``is_error=True`` so the dispatch loop in ``AgentSession`` surfaces it
    to the model rather than aborting the turn. A result that has arrived is
    returned although the cancel is set by then: what the tool did, the start
    of a job for instance, must be known. Only its images are not kept, nor is
    one that cannot be stored; a text item says so in the place of each.

    A cancel ends the wait whatever the server and the event loop are doing: at
    once for a call that has not entered the client, and otherwise when the
    call has ended or ``CANCEL_GRACE_SECONDS`` have passed. A call that is
    given up, on a cancel or because the wait for it ran out, has one result,
    whose ``cancelled_as`` says how far it got. What the call may still do is
    dropped.

    Parameters
    ----------
    name : str
        Tool name as exposed by the server.
    input : dict
        Tool arguments matching the tool's input schema.
    cancel : CancelToken
        Polled while the call is in flight; cancels the call when set. Read
        again before an image of the result is stored.
    timeout : float, optional
        Base per-call timeout in seconds (default ``60.0``). Widened
        automatically for blocking long-poll tools -- see
        :func:`_effective_timeout`.

    Returns
    -------
    McpToolResult
        The converted result, possibly flagged ``is_error=True``.
    """
    if self.state != self.STATE_READY:
      return error_result("MCP server '%s' not ready" % self.config.name)
    call = _ToolCall(cancel)
    try:
      # Blocking long-poll tools (phenix_get_status with a large wait_s) need
      # the transport timeout widened to cover the server-side wait, or the
      # call aborts at 60s while the job runs on (the running-jobs skill drives
      # wait_s up to 900). _effective_timeout is a no-op for ordinary calls.
      eff_timeout = _effective_timeout(input, timeout)
      # The client bounds the call by `eff_timeout`; the wait gets a slightly
      # larger bound, so that the client's timeout gives the error in the
      # common case and this one is a last resort against a wedged loop.
      raw = self._wait_for_call(
        call, self._async_call(call, name, input, timeout=eff_timeout),
        timeout=eff_timeout + 30.0)
      # _convert_result stays inside the try: what it raises on a result it
      # cannot read must become an error result -- not escape call_tool's
      # never-raise contract.
      return self._convert_result(raw, cancel)
    except _GivenUp as exc:
      return error_result("Tool call failed: %s" % exc,
                          cancelled_as=call.give_up())
    except Exception as exc:
      return error_result("Tool call failed: %s" % _said(exc))

  # ---- test hooks ----------------------------------------------------------

  def _inject_in_process_app(self, app):
    """Swap in a FastMCP app served via ``FastMCPTransport`` (test seam).

    Avoids spawning a subprocess. Used by unit tests only.

    Parameters
    ----------
    app : object
        A FastMCP app instance to serve in-process.
    """
    self._in_process_app = app

  # ---- async surface -------------------------------------------------------

  def _subprocess_env(self):
    """Build the subprocess environment for this server.

    Starts from os.environ, merges the server's own sanitized env, then --
    only when the server opts in via inject_phenix_env (default True) --
    overlays the authoritative PHENIX_PROJECT_DIR / PHENIX_AGENT_HOME.

    Returns
    -------
    dict
        The environment to hand to the spawned MCP-server subprocess.
    """
    import os
    env = dict(os.environ)
    if getattr(self.config, "env", None):
      from qttbx.widgets.chat.agent.profile import sanitize_server_env
      env.update(sanitize_server_env(self.config.env))
    if getattr(self.config, "inject_phenix_env", True):
      env.update(phenix_server_env(self.project_dir))
    else:
      # A foreign server (inject_phenix_env=False, e.g. Coot) must not see the
      # Phenix scoping vars. The flag skips the overlay above, but they can
      # still leak in from os.environ if the user exported them -- strip those
      # so scoping never reaches a non-Phenix subprocess.
      for k in phenix_server_env(self.project_dir):
        env.pop(k, None)
    return env

  async def _async_start(self):
    """Open the client connection and populate ``self.tools``.

    Validates the resolved command and raises before connecting.

    Raises
    ------
    libtbx.utils.Sorry
        When the command is empty or not found on ``PATH``.
    """
    from fastmcp import Client
    if self._in_process_app is not None:
      from fastmcp.client.transports import FastMCPTransport
      transport = FastMCPTransport(self._in_process_app)
    else:
      from fastmcp.client.transports import StdioTransport
      cmd = self._expanded_command()
      if not cmd or not cmd[0]:
        raise Sorry(
          "MCP server '%s': empty command. The profile's `command` field "
          "resolved to an empty string — check the profile JSON for an "
          "unset variable expansion or a missing command entry."
          % self.config.name)
      if not shutil.which(cmd[0]):
        raise Sorry("MCP server '%s': command not found: %s" %
                    (self.config.name, cmd[0]))
      env = self._subprocess_env()
      transport = StdioTransport(command=cmd[0], args=cmd[1:], env=env)
    self._client_cm = Client(transport)
    self._client = await self._client_cm.__aenter__()
    raw_tools = await self._client.list_tools()
    self.tools = [self._tool_to_spec(t) for t in raw_tools]

  async def _async_call(self, call, name, input, timeout):
    """Run the tool call as a task, and cancel it once the call is over.

    The one that waits for the result may be gone by then, so nothing here
    depends on it. This stays with the task until it ends, also when the task
    resists its cancel, and takes whatever it ends on.

    Parameters
    ----------
    call : _ToolCall
        Polled while the task runs.
    name : str
        Tool name.
    input : dict
        Tool arguments.
    timeout : float
        Per-call timeout in seconds.

    Returns
    -------
    object
        The raw ``CallToolResult`` from fastmcp, also when the call was over
        by the time it came.

    Raises
    ------
    _GivenUp
        When the call is over and has no result, whether it ended on its cancel
        or on an error, and whether that was before or after the look at
        ``call`` that found it over.
    """
    task = asyncio.ensure_future(
      self._enter_client(call, name, input, timeout))
    while not task.done() and not call.is_over:
      await asyncio.wait({task}, timeout=_POLL_SECONDS)
    if not task.done():
      task.cancel()
      await asyncio.wait({task})
    if call.is_over and (task.cancelled() or task.exception() is not None):
      raise _GivenUp("Cancelled")
    return task.result()

  async def _enter_client(self, call, name, input, timeout):
    """The operation of a tool call: enter the client, unless the call is over.

    That is decided here, in the first step of the task, and not where the task
    is made: a Stop can come in between, and the client would then be entered
    for a turn that is stopped.

    ``raise_on_error=False`` makes fastmcp return a ``CallToolResult`` with
    ``is_error=True`` instead of raising ``ToolError`` on tool-raised
    exceptions.
    """
    call.enter()
    return await self._client.call_tool(
      name, input, timeout=timeout, raise_on_error=False)

  # ---- conversion ----------------------------------------------------------

  def _expanded_command(self):
    """Build the command vector, preserving a possibly-empty command slot.

    The leading element is kept even when empty so callers can detect the
    "command unset" case; ``_async_start`` validates it.

    Returns
    -------
    list of str
        ``[command] + args`` with ``command`` coerced to ``""`` if unset.
    """
    # An empty leading element guards against a previous filter dropping it
    # and silently promoting args[0] to the command slot.
    cmd = [self.config.command or ""] + list(getattr(self.config, "args", []))
    return cmd

  def _tool_to_spec(self, raw):
    """Build a ``ToolSpec`` from a raw MCP tool and record its risk."""
    name = raw.name
    self._risk_by_name[name] = _derive_risk(raw)
    return ToolSpec(
      name=name,
      description=getattr(raw, "description", "") or "",
      # mcp >= 2 names it input_schema (inputSchema is a deprecated alias
      # that warns); mcp 1.x has only inputSchema.
      input_schema=getattr(raw, "input_schema", None)
        or getattr(raw, "inputSchema", None) or {})

  def risk_for(self, name):
    """Return the risk class for ``name`` (``"write"`` if unknown)."""
    return self._risk_by_name.get(name, "write")

  def _convert_result(self, raw, cancel):
    """Convert a raw fastmcp result into an ``McpToolResult``.

    Text and resource items are copied through; image items are
    base64-decoded and persisted via ``self.storage``, with the resulting
    sha256 referenced on the item. Once ``cancel`` is set no image is
    persisted, and a text item says so in its place. So it does, with the
    reason, for an image that cannot be stored: in a directory that cannot be
    written, or on a full disk. The rest of the result is kept.

    Parameters
    ----------
    raw : object
        The ``CallToolResult`` of the call.
    cancel : CancelToken
        That of the call.

    Returns
    -------
    McpToolResult
        The converted result, preserving the raw ``is_error`` flag.
    """
    items = []
    is_error = bool(getattr(raw, "is_error", False))
    content = getattr(raw, "content", None) or []
    for entry in content:
      t = getattr(entry, "type", None)
      if t == "text":
        items.append(McpToolItem(type="text",
                                 text=getattr(entry, "text", "")))
      elif t == "image":
        import base64
        data_b64 = getattr(entry, "data", "")
        mime = getattr(entry, "mimeType", None) or \
               getattr(entry, "mime_type", "image/png")
        try:
          data = base64.b64decode(data_b64)
        except Exception as exc:
          # Surface the failure instead of silently storing a 0-byte image the
          # model can't see / interpret.
          items.append(McpToolItem(
            type="text",
            text="[image dropped: invalid base64 (%s)]" % exc))
          continue
        if cancel.is_set():
          # The turn may be over, and nothing is written for one that is.
          items.append(McpToolItem(
            type="text", text="[image not kept: the turn was stopped]"))
          continue
        try:
          att = self.storage.store_attachment(
            self.conv_id, data, mime)
        except Exception as exc:
          why = " ".join(_said(exc).split())
          try:
            print("MCP %s: an image was not kept: %s"
                  % (self.config.name, why), file=self.log)
          except Exception:
            pass                         # the log can be on the same full disk
          items.append(McpToolItem(
            type="text", text="[image not kept: %s]" % why))
          continue
        items.append(McpToolItem(type="image",
                                 sha256=att.sha256, mime=mime))
      elif t == "resource":
        # An EmbeddedResource nests its uri/text under entry.resource (a
        # TextResourceContents / BlobResourceContents), not on the entry
        # itself; reading them off the entry yields empty strings and the
        # resource content is silently dropped.
        resource = getattr(entry, "resource", None)
        uri = getattr(resource, "uri", "") or ""
        text_excerpt = getattr(resource, "text", None) or ""
        if not text_excerpt:
          # A BlobResourceContents carries base64 binary in .blob, not .text.
          # We can't inline binary as text, but note it (mime + size) rather
          # than silently dropping it to a bare "Resource <uri>".
          blob = getattr(resource, "blob", None)
          if blob:
            mime = getattr(resource, "mimeType", None) or \
                   getattr(resource, "mime_type", None)
            # Decoded size from the base64 LENGTH -- don't materialize a
            # possibly-large payload just to count it. Approximate (ignores
            # any wrapping whitespace) but fine for a human-readable note.
            try:
              b64 = "".join(str(blob).split())
              nbytes = max(0, (len(b64) // 4) * 3 - b64.count("="))
            except Exception:
              nbytes = None
            text_excerpt = "[binary resource%s%s]" % (
              " %s" % mime if mime else "",
              " %d bytes" % nbytes if nbytes is not None else "")
        items.append(McpToolItem(type="resource",
                                 uri=str(uri),
                                 text_excerpt=text_excerpt))
    return McpToolResult(content=items, is_error=is_error)

  # ---- event loop helpers --------------------------------------------------

  def _start_loop(self):
    if self._loop is not None:
      return
    self._loop = asyncio.new_event_loop()
    self._loop_thread = threading.Thread(
      target=self._loop.run_forever,
      name="mcp-loop-%s" % self.config.name, daemon=True)
    self._loop_thread.start()

  def _stop_loop(self):
    if self._loop is None:
      return
    loop = self._loop
    thread = self._loop_thread
    loop.call_soon_threadsafe(loop.stop)
    if thread is not None:
      thread.join(timeout=2.0)
    # Only close once the loop thread has actually exited. If the join timed
    # out (a coroutine wedged the loop so run_forever never returned) the
    # loop is still running, and loop.close() would raise "Cannot close a
    # running event loop". Skip the close in that case and let the daemon
    # thread die with the process; null out the handles either way.
    thread_stopped = thread is None or not thread.is_alive()
    if thread_stopped and not loop.is_running():
      loop.close()
    self._loop = None
    self._loop_thread = None

  def _wait_for_call(self, call, coro, timeout):
    """Submit a tool call to the loop thread and wait for it, for as long as
    somebody wants its result.

    The wait looks at the token itself, so it ends on a Stop also when the loop
    is stalled. The future is never cancelled: that would end ``coro``, which
    is what cancels the call when the loop runs again, and leave the call to
    run to its end. The caller gives the call up instead (``give_up``).

    Parameters
    ----------
    call : _ToolCall
    coro : coroutine
        ``_async_call`` of ``call``.
    timeout : float
        Maximum seconds to wait.

    Returns
    -------
    object
        Whatever ``coro`` returns.

    Raises
    ------
    _GivenUp
        On a Stop: at once if the call has not entered the client, since it
        never will, and after ``CANCEL_GRACE_SECONDS`` otherwise. Also when
        ``timeout`` has passed.
    Exception
        What ``coro`` raises.
    """
    import concurrent.futures
    future = asyncio.run_coroutine_threadsafe(coro, self._loop)
    leave_at = time.monotonic() + timeout
    why = ("MCP server '%s': async operation timed out after %.0fs"
           % (self.config.name, timeout))
    stopped = False
    while True:
      left = leave_at - time.monotonic()
      concurrent.futures.wait([future],
                              timeout=max(0.0, min(left, _POLL_SECONDS)))
      if future.done():
        return future.result()
      if not stopped and call.cancel.is_set():
        stopped, why = True, "Cancelled"
        if call.give_up() == NOT_DISPATCHED:
          break
        leave_at = min(leave_at, time.monotonic() + CANCEL_GRACE_SECONDS)
      elif left <= 0:
        break
    # The loop refers to its tasks only weakly, so a call that resists its
    # cancel could be collected while it runs.
    self._left_behind.add(future)
    future.add_done_callback(self._left_behind.discard)
    raise _GivenUp(why)

  def _run_async(self, coro, timeout=60.0):
    """Submit ``coro`` to the loop thread and block for its result.

    For ``start`` and ``stop``; a tool call has a wait of its own
    (``_wait_for_call``). Bounded so a wedged MCP server (a subprocess stuck on
    startup, or one that does not exit) can't block the caller forever. A
    window starts its servers on the GUI thread, which an unbounded wait would
    freeze. As it closes it stops them on a thread that it can leave behind
    (``agent/deadline.py``).

    Parameters
    ----------
    coro : coroutine
        Coroutine scheduled on the connection's event loop.
    timeout : float, optional
        Maximum seconds to block. Defaults to ``60.0``.

    Returns
    -------
    object
        Whatever ``coro`` returns.

    Raises
    ------
    libtbx.utils.Sorry
        When ``coro`` does not finish within ``timeout`` seconds; the
        pending task is cancelled before raising.
    """
    import concurrent.futures
    future = asyncio.run_coroutine_threadsafe(coro, self._loop)
    try:
      return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
      future.cancel()
      raise Sorry(
        "MCP server '%s': async operation timed out after %.0fs"
        % (self.config.name, timeout))

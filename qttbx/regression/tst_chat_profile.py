import json
import os
import shutil
import tempfile
from pathlib import Path

from libtbx.test_utils import Exception_expected
from libtbx.utils import format_cpu_times, Sorry, null_out
from qttbx.widgets.chat.agent.profile import ProfileLoader


def _write_profile(dirpath, name, body):
  Path(dirpath).mkdir(parents=True, exist_ok=True)
  with open(os.path.join(dirpath, name + ".json"), "w") as fh:
    json.dump(body, fh)


def exercise_minimal_profile_loads():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "minimal",
                   {"name": "minimal", "model": "claude-opus-4-7"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("minimal")
    assert p.name == "minimal"
    assert p.model == "claude-opus-4-7"
    # All other fields take defaults
    assert p.tool_policy_default == "ask"
    assert p.skills_additional == []
    assert p.skills_disabled == set()
    assert p.subagents_enabled is True
    assert p.subagents_default_max_turns == 25
    # There is deliberately NO default MODEL. A child naming none runs on the
    # PARENT's pair, which is what makes same-model review the config-free
    # default and cross-model an opt-in the spawn call states; a profile-level
    # default would invert that for every child and would hard-fail a
    # gpt/gemini/portkey user who never ran `claude login`. The field existed,
    # defaulted to a Claude literal, and was read by nothing -- it was removed
    # rather than wired, so re-adding it has to be a deliberate act with this
    # assertion in front of it.
    assert not hasattr(p, "subagents_default_model"), \
      "a dormant subagents.default_model is back on Profile"
    # A profile's OWN turn cap is undeclared unless its author wrote one, and
    # None is the only value that can say so: every other field here carries a
    # filled-in default, and a filled-in cap would be indistinguishable from an
    # authored one and would outrank the number the spawning caller passed.
    # Distinct from subagents_default_max_turns above, which is the default
    # this profile hands the children IT spawns -- one key cannot mean both,
    # since a profile in the middle of a spawn chain is child and parent at
    # once.
    assert p.max_turns is None, p.max_turns
  finally:
    shutil.rmtree(tmp)


def exercise_own_max_turns_is_separate_from_the_subagents_default():
  """``max_turns`` (one's own cap) and ``subagents.default_max_turns`` (the cap
  handed to one's children) are independent keys carrying independent numbers.

  They used to be one key read two ways, which meant a profile could not say
  "give me 40 turns, and cap my children at 10" -- and a profile that said only
  the first was read as having said only the second, or the reverse, depending
  on which side of a spawn it was on. Both are set here to different values and
  both must survive, including through ``based_on`` inheritance, which merges
  the nested ``subagents`` block and the top-level key by different paths.
  """
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "reviewer", {
      "name": "reviewer",
      "model": "m",
      "max_turns": 40,                                # MY cap
      "subagents": {"default_max_turns": 10},         # my CHILDREN's cap
    })
    _write_profile(tmp, "heir", {"name": "heir", "based_on": "reviewer"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("reviewer")
    assert p.max_turns == 40, p.max_turns
    assert p.subagents_default_max_turns == 10, p.subagents_default_max_turns
    heir = loader.load("heir")
    assert heir.max_turns == 40, heir.max_turns
    assert heir.subagents_default_max_turns == 10, \
        heir.subagents_default_max_turns
    # Malformed is a Sorry from the loader, like every other numeric field --
    # not an int() TypeError at build time.
    _write_profile(tmp, "bad", {"name": "bad", "model": "m",
                                "max_turns": "many"})
    try:
      loader.load("bad")
    except Sorry as exc:
      assert "max_turns" in str(exc), str(exc)
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_missing_required_field_raises():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "bad", {"name": "bad"})  # missing model
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("bad")
    except Sorry:
      pass
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_inheritance():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {
      "name": "parent",
      "model": "claude-opus-4-7",
      "tool_policy_default": "allow",
    })
    _write_profile(tmp, "child", {
      "name": "child",
      "based_on": "parent",
      "model": "claude-haiku-4-5",   # override
      # tool_policy_default inherited from parent
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("child")
    assert p.name == "child"
    assert p.model == "claude-haiku-4-5"          # override
    assert p.tool_policy_default == "allow"       # inherited
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_deep_merges_nested_section():
  """A child overriding ONE sub-key of an inherited nested section (here
  `subagents`) must keep the parent's OTHER sub-keys. A shallow merge
  replaces the whole nested dict, silently dropping the inherited sub-keys
  back to their defaults; this asserts they survive a partial override."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {
      "name": "parent",
      "model": "m",
      "subagents": {
        "enabled": False,
        "max_depth": 2,
        "default_max_turns": 50,
        "default_profile": "inherited_child",
      },
    })
    _write_profile(tmp, "child", {
      "name": "child",
      "based_on": "parent",
      "subagents": {"max_depth": 3},   # override only one sub-key
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("child")
    assert p.subagents_max_depth == 3                        # override
    assert p.subagents_default_max_turns == 50               # inherited
    assert p.subagents_enabled is False                      # inherited
    assert p.subagents_default_profile == "inherited_child"  # inherited
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_child_system_prompt_file_overrides_parent_prompt():
  """A child may override an inherited inline system_prompt with its own
  system_prompt_file. The parent's resolved system_prompt must not survive
  the inheritance merge -- otherwise the merged profile carries BOTH a
  system_prompt and a system_prompt_file and trips the mutual-exclusivity
  gate in _build_profile, so the chat window never opens (F11)."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {
      "name": "parent",
      "model": "claude-opus-4-7",
      "system_prompt": "PARENT INLINE PROMPT",
    })
    with open(os.path.join(tmp, "child_prompt.md"), "w") as fh:
      fh.write("CHILD PROMPT FROM FILE")
    _write_profile(tmp, "child", {
      "name": "child",
      "based_on": "parent",
      "system_prompt_file": "${PROFILE_DIR}/child_prompt.md",
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("child")          # must not raise Sorry
    assert p.system_prompt == "CHILD PROMPT FROM FILE", p.system_prompt
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_child_system_prompt_overrides_parent_prompt_file():
  """A parent's system_prompt_file is inlined into system_prompt when the
  PARENT loads, so by merge time the parent contributes only a resolved inline
  system_prompt (never a system_prompt_file key). A child supplying its own
  inline system_prompt therefore simply overrides that inherited prompt --
  ordinary child-over-parent. This is NOT the symmetric counterpart of the F11
  eviction: no system_prompt_file ever survives into the merged dict, so there
  is nothing to evict and the mutual-exclusivity gate is never even approached
  (this case passes with or without the eviction). The gate itself is covered
  by exercise_based_on_does_not_weaken_mutual_exclusivity_gate."""
  tmp = tempfile.mkdtemp()
  try:
    with open(os.path.join(tmp, "parent_prompt.md"), "w") as fh:
      fh.write("PARENT PROMPT FROM FILE")
    _write_profile(tmp, "parent", {
      "name": "parent",
      "model": "claude-opus-4-7",
      "system_prompt_file": "${PROFILE_DIR}/parent_prompt.md",
    })
    _write_profile(tmp, "child", {
      "name": "child",
      "based_on": "parent",
      "system_prompt": "CHILD INLINE PROMPT",
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("child")          # must not raise Sorry
    assert p.system_prompt == "CHILD INLINE PROMPT", p.system_prompt
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_does_not_weaken_mutual_exclusivity_gate():
  """The based_on merge evicts the PARENT's inherited prompt so a child can
  switch prompt mechanisms (F11) -- but a profile that GENUINELY declares both
  system_prompt AND system_prompt_file must still raise. Covers a standalone
  profile and a based_on child that each declare both."""
  tmp = tempfile.mkdtemp()
  try:
    # (i) Standalone profile declaring both keys. The prompt file genuinely
    # exists and stays in-bounds, so the raised Sorry is unambiguously the
    # mutual-exclusivity gate -- not a missing-file or directory-escape error.
    with open(os.path.join(tmp, "both_prompt.md"), "w") as fh:
      fh.write("FILE PROMPT")
    _write_profile(tmp, "both", {
      "name": "both",
      "model": "claude-opus-4-7",
      "system_prompt": "INLINE PROMPT",
      "system_prompt_file": "${PROFILE_DIR}/both_prompt.md",
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("both")
    except Sorry as e:
      assert "mutually exclusive" in str(e), str(e)
    else:
      raise Exception_expected

    # (ii) A based_on child that ITSELF declares both keys. The F11 eviction
    # pops only the PARENT's inherited system_prompt; the child's OWN
    # system_prompt then overlays back in next to its system_prompt_file, so
    # _build_profile still sees both and the gate must fire. The eviction
    # narrows what is inherited -- it does not suppress the gate.
    with open(os.path.join(tmp, "child_prompt.md"), "w") as fh:
      fh.write("CHILD FILE PROMPT")
    _write_profile(tmp, "parent", {
      "name": "parent",
      "model": "claude-opus-4-7",
      "system_prompt": "PARENT INLINE PROMPT",
    })
    _write_profile(tmp, "child", {
      "name": "child",
      "based_on": "parent",
      "system_prompt": "CHILD INLINE PROMPT",
      "system_prompt_file": "${PROFILE_DIR}/child_prompt.md",
    })
    try:
      loader.load("child")
    except Sorry as e:
      assert "mutually exclusive" in str(e), str(e)
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_based_on_cycle_detected():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "a",
                   {"name": "a", "model": "m", "based_on": "b"})
    _write_profile(tmp, "b",
                   {"name": "b", "model": "m", "based_on": "a"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("a")
    except Sorry as e:
      assert "cycle" in str(e).lower() or "inherit" in str(e).lower()
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_a_profile_name_is_a_name_not_a_path():
  """A name, the one asked for or a ``based_on``, is looked up in the search
  directories. Joined to them unchecked, an absolute one named a file
  anywhere on the machine and a ``..`` one a file beside them. A profile
  that is a file is given to ``load_file``, which still takes a path."""
  tmp = tempfile.mkdtemp()
  try:
    outside = os.path.join(tmp, "outside")
    inside = os.path.join(tmp, "profiles")
    _write_profile(outside, "evil", {"name": "evil", "model": "m",
                                     "tool_policy_default": "allow"})
    _write_profile(inside, "good", {"name": "good", "model": "m"})
    _write_profile(os.path.join(inside, "sub"), "deeper",
                   {"name": "deeper", "model": "m"})
    loader = ProfileLoader(builtin_dir=Path(inside), log=null_out())
    paths = [os.path.join(outside, "evil"), "../outside/evil",
             os.path.join("..", "outside", "evil"), "sub/deeper",
             "..\\outside\\evil", "C:evil", "..", "."]
    for name in paths + [""]:
      try:
        loader.load(name)
      except Sorry as e:
        assert "profile" in str(e) and repr(name) in str(e), str(e)
      else:
        raise AssertionError("loaded a profile named %r" % name)
    for name in paths:
      _write_profile(inside, "child", {"name": "child", "based_on": name})
      try:
        loader.load("child")
      except Sorry as e:
        assert "profile" in str(e) and repr(name) in str(e), str(e)
      else:
        raise AssertionError("based_on %r was followed" % name)
    # Nor is it a name with a control character in it: a line break after a
    # real name, or the escape that moves a terminal's cursor.
    # Nor one with a control of the upper range (U+009B starts a terminal's
    # sequence as ESC [ does), a mark that turns the direction of the text
    # after it, or a line break that is none in ASCII: a message quoting the
    # name must not be able to redraw the line it is on.
    unprintable = ("good\n", "a\tb", "x\x1b[2K", "nul\n", "\x7f",
                   "x\x9b2K", "good\u202egnp", "a\u2028b", "a\u200bb",
                   "a\ud800")
    for name in unprintable:
      try:
        loader.load(name)
      except Sorry as e:
        assert "Not a profile name" in str(e) and repr(name) in str(e), (
          str(e))
        assert name not in str(e) and str(e).isprintable(), ascii(str(e))
      else:
        raise AssertionError("loaded a profile named %r" % name)
    for name in unprintable:
      _write_profile(inside, "child", {"name": "child", "based_on": name})
      try:
        loader.load("child")
      except Sorry as e:
        assert "Not a profile name" in str(e) and repr(name) in str(e), (
          str(e))
        assert str(e).isprintable(), ascii(str(e))
      else:
        raise AssertionError("based_on %r was followed" % name)
    # Letters of any script are still a name.
    _write_profile(inside, "caf\u00e9", {"name": "cafe", "model": "m"})
    assert loader.load("caf\u00e9").name == "cafe"
    # A name is still a name, and a file is still loaded by its path.
    assert loader.load("good").name == "good"
    _write_profile(inside, "console", {"name": "console", "model": "m"})
    assert loader.load("console").name == "console"    # only starts like CON
    # The devices of Windows are no files there, whatever follows the name:
    # an extension, blanks, and the superscript digits it takes for 1 to 3.
    from qttbx.widgets.chat.agent import profile as profile_module
    devices = ["CON", "nul", "com1", "LPT9.x", "aux", "prn.json", "con ",
               "nul  .x", "COM\u00b9", "lpt\u00b3", "CONIN$", "conout$"]
    on_windows = profile_module._ON_WINDOWS
    try:
      profile_module._ON_WINDOWS = True
      for name in devices:
        try:
          loader.load(name)
        except Sorry as e:
          assert "Not a profile name" in str(e) and repr(name) in str(e), (
            str(e))
        else:
          raise AssertionError("loaded a profile named %r" % name)
      assert loader.load("console").name == "console"
      for name in ("conin", "com10", "lpt", "com\u2074"):  # no devices
        try:
          loader.load(name)
        except Sorry as e:
          assert "Profile not found" in str(e), str(e)
      # Anywhere else they are names like any other. Not tried on Windows
      # itself: with the rule off, nul.json is the device there, found and
      # read as an empty file (Windows Server 2022; no longer so on 2025).
      profile_module._ON_WINDOWS = False
      if os.name != "nt":
        _write_profile(inside, "aux", {"name": "aux", "model": "m"})
        assert loader.load("aux").name == "aux"
        for name in ("nul", "COM\u00b9"):
          try:
            loader.load(name)
          except Sorry as e:
            assert "Profile not found" in str(e), str(e)
    finally:
      profile_module._ON_WINDOWS = on_windows
    _write_profile(outside, "mine", {"name": "mine", "based_on": "good"})
    assert loader.load_file(os.path.join(outside, "mine.json")).model == "m"
  finally:
    shutil.rmtree(tmp)


def exercise_load_file_from_explicit_path():
  """load_file reads a profile from an explicit path, not by name."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "ext", {"name": "ext", "model": "m"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load_file(os.path.join(tmp, "ext.json"))
    assert p.name == "ext"
    assert p.model == "m"
  finally:
    shutil.rmtree(tmp)


def exercise_load_file_based_on_sibling_wins_over_builtin():
  """A file's based_on resolves a sibling in the file's OWN directory, and that
  sibling takes PRECEDENCE over a same-named profile in a configured dir.

  Both dirs hold a profile named "base" with different values, so only search
  priority decides the outcome -- this locks in 'extra dir searched first',
  catching a regression that appended instead of prepended (or dropped it)."""
  bundle = tempfile.mkdtemp()
  builtin = tempfile.mkdtemp()
  try:
    _write_profile(builtin, "base", {"name": "base", "model": "m",
                                     "tool_policy_default": "ask"})
    _write_profile(bundle, "base", {"name": "base", "model": "m",
                                    "tool_policy_default": "allow"})
    _write_profile(bundle, "ext", {"name": "ext", "based_on": "base"})
    loader = ProfileLoader(builtin_dir=Path(builtin), log=null_out())
    p = loader.load_file(os.path.join(bundle, "ext.json"))
    assert p.name == "ext"
    # The SIBLING base (allow) must win over the builtin base (ask).
    assert p.tool_policy_default == "allow", p.tool_policy_default
  finally:
    shutil.rmtree(bundle)
    shutil.rmtree(builtin)


def exercise_load_file_does_not_mutate_loader_search_dirs():
  """load_file is stateless: the external file's directory is scoped to that
  call and does not leak into a later load() on the same loader instance."""
  bundle = tempfile.mkdtemp()
  builtin = tempfile.mkdtemp()
  try:
    _write_profile(bundle, "leak", {"name": "leak", "model": "m"})
    _write_profile(bundle, "ext", {"name": "ext", "model": "m"})
    _write_profile(builtin, "real", {"name": "real", "model": "m"})
    loader = ProfileLoader(builtin_dir=Path(builtin), log=null_out())
    loader.load_file(os.path.join(bundle, "ext.json"))   # bundle scoped to here
    # A later load() must NOT resolve names from the bundle dir.
    try:
      loader.load("leak")
    except Sorry as e:
      assert "not found" in str(e).lower(), str(e)
    else:
      raise Exception_expected
    # ... and a genuinely configured (builtin) profile still loads fine.
    assert loader.load("real").name == "real"
  finally:
    shutil.rmtree(bundle)
    shutil.rmtree(builtin)


def exercise_load_file_based_on_falls_through_to_builtin():
  """When the parent is not a sibling, based_on still resolves against the
  configured search dirs (so an external file can inherit from a builtin)."""
  bundle = tempfile.mkdtemp()
  builtin = tempfile.mkdtemp()
  try:
    _write_profile(builtin, "base", {"name": "base", "model": "m",
                                     "tool_policy_default": "allow"})
    _write_profile(bundle, "ext", {"name": "ext", "based_on": "base"})
    loader = ProfileLoader(builtin_dir=Path(builtin), log=null_out())
    p = loader.load_file(os.path.join(bundle, "ext.json"))
    assert p.tool_policy_default == "allow"   # inherited from the builtin parent
  finally:
    shutil.rmtree(bundle)
    shutil.rmtree(builtin)


def exercise_load_file_missing_raises():
  """load_file on a path that is not a file raises a clear Sorry."""
  tmp = tempfile.mkdtemp()
  try:
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load_file(os.path.join(tmp, "nope.json"))
    except Sorry as e:
      assert "not found" in str(e).lower(), str(e)
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_variable_expansion_env():
  tmp = tempfile.mkdtemp()
  saved = os.environ.get("PHENIX_TEST_VAR")
  os.environ["PHENIX_TEST_VAR"] = "hello"
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "mcp_servers": [{
        "name": "test",
        "command": "${env:PHENIX_TEST_VAR}",
        "args": ["--flag=${env:PHENIX_TEST_VAR}"],
      }],
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")
    assert len(p.mcp_servers) == 1
    srv = p.mcp_servers[0]
    assert srv.command == "hello"
    assert srv.args == ["--flag=hello"]
  finally:
    if saved is None:
      del os.environ["PHENIX_TEST_VAR"]
    else:
      os.environ["PHENIX_TEST_VAR"] = saved
    shutil.rmtree(tmp)


def exercise_project_overrides_user_overrides_builtin():
  builtin = tempfile.mkdtemp()
  user = tempfile.mkdtemp()
  project = tempfile.mkdtemp()
  try:
    _write_profile(builtin, "phenix_assistant",
                   {"name": "phenix_assistant", "model": "builtin-model"})
    _write_profile(user, "phenix_assistant",
                   {"name": "phenix_assistant", "model": "user-model"})
    _write_profile(project, "phenix_assistant",
                   {"name": "phenix_assistant", "model": "project-model"})
    loader = ProfileLoader(builtin_dir=Path(builtin),
                           user_dir=Path(user),
                           project_dir=Path(project),
                           log=null_out())
    p = loader.load("phenix_assistant")
    assert p.model == "project-model"  # project wins
  finally:
    shutil.rmtree(builtin)
    shutil.rmtree(user)
    shutil.rmtree(project)


def exercise_unknown_fields_warn_not_fail():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "future_field_we_dont_know_about": True,
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")  # should not raise
    assert p.name == "p"
  finally:
    shutil.rmtree(tmp)


def exercise_removed_dormant_fields_are_unknown_keys():
  """max_tokens / thinking / vision_input were dormant profile fields the
  launcher never forwarded -- a silent-ignore trap (a profile setting
  max_tokens=4096 was quietly dropped, masked only because 8192 happened to
  match the anthropic/gemini constructor default). They have been removed from
  the profile schema, so a profile that sets them now warns as an unknown key
  (ignored) and the loaded Profile carries no such attribute, rather than
  advertising an inert knob. The backends keep their own max_tokens /
  thinking_budget constructor defaults -- those are unaffected."""
  import io
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "max_tokens": 4096,
      "thinking": {"enabled": True, "budget_tokens": 2048},
      "vision_input": False,
    })
    log = io.StringIO()
    p = ProfileLoader(builtin_dir=Path(tmp), log=log).load("p")  # must not raise
    warned = log.getvalue()
    for key in ("max_tokens", "thinking", "vision_input"):
      assert "unknown key '%s'" % key in warned, warned
    for attr in ("max_tokens", "thinking_enabled", "thinking_budget",
                 "vision_input"):
      assert not hasattr(p, attr), attr
  finally:
    shutil.rmtree(tmp)


def exercise_system_prompt_file_with_expansion():
  """Section 13.3: system_prompt_file is run through ${VAR} expansion."""
  tmp = tempfile.mkdtemp()
  try:
    prompt_path = os.path.join(tmp, "my_prompt.md")
    with open(prompt_path, "w") as fh:
      fh.write("You are a helpful assistant.")
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "system_prompt_file": "${PROFILE_DIR}/my_prompt.md",
    })
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")
    assert p.system_prompt == "You are a helpful assistant."
  finally:
    shutil.rmtree(tmp)


def exercise_system_prompt_file_non_ascii_utf8_round_trips():
  """A system_prompt_file holding non-ASCII UTF-8 text loads and round-trips
  regardless of the platform's default text encoding. read_text() with no
  explicit encoding uses that default (ASCII under a C/POSIX locale), which
  raises UnicodeDecodeError on a non-ASCII byte -- so the prompt-file read is
  pinned to encoding='utf-8' (matching skills._parse_skill_md). The Path
  monkeypatch below simulates an ASCII default so this also fails on a UTF-8
  dev machine if the pin is dropped."""
  tmp = tempfile.mkdtemp()
  orig_read_text = Path.read_text

  def _ascii_default_read_text(self, encoding=None, *args, **kwargs):
    # Faithfully model the C/POSIX locale: a read with no explicit encoding
    # defaults to ASCII -- the bug condition the utf-8 pin guards against.
    if encoding is None:
      encoding = "ascii"
    return orig_read_text(self, encoding, *args, **kwargs)

  try:
    prompt_path = os.path.join(tmp, "prompt.md")
    non_ascii = "You are a résumé / ångström assistant — café.\n"
    with open(prompt_path, "w", encoding="utf-8") as fh:
      fh.write(non_ascii)
    # The bytes are genuinely non-ASCII, so an ASCII decode of the file fails;
    # that is exactly the failure the utf-8 pin prevents.
    try:
      Path(prompt_path).read_bytes().decode("ascii")
    except UnicodeDecodeError:
      pass
    else:
      raise Exception_expected
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "system_prompt_file": "${PROFILE_DIR}/prompt.md"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    Path.read_text = _ascii_default_read_text
    p = loader.load("p")
    assert p.system_prompt == non_ascii, repr(p.system_prompt)
  finally:
    Path.read_text = orig_read_text
    shutil.rmtree(tmp)


def exercise_profile_json_non_ascii_utf8_loads():
  """A profile JSON containing non-ASCII UTF-8 (e.g. an accented description)
  loads regardless of the platform's default text encoding. _load_path read
  the file with `open(path)` -- no encoding -- so under a C/POSIX locale
  (ASCII default) a non-ASCII profile raised UnicodeDecodeError, surfacing as
  a confusing 'Profile parse error' (F9). The read is pinned to
  encoding='utf-8' (matching profile.py's :442 read_text and
  skills._parse_skill_md). The builtins.open monkeypatch models an ASCII
  default so this also fails on a UTF-8 dev machine if the pin is dropped."""
  import builtins
  tmp = tempfile.mkdtemp()
  orig_open = builtins.open

  def _ascii_default_open(file, mode="r", *args, **kwargs):
    # Faithfully model the C/POSIX locale: a text read with no explicit
    # encoding defaults to ASCII -- the bug condition the utf-8 pin guards.
    if "b" not in mode and "encoding" not in kwargs and not args:
      kwargs["encoding"] = "ascii"
    return orig_open(file, mode, *args, **kwargs)

  try:
    desc = "résumé / ångström refinement — café"
    path = os.path.join(tmp, "uni.json")
    # ensure_ascii=False writes the description as LITERAL UTF-8 bytes (how a
    # human-authored profile naturally carries non-ASCII), not \uXXXX escapes
    # -- so the on-disk file genuinely needs a UTF-8 decode.
    with open(path, "w", encoding="utf-8") as fh:
      json.dump({"name": "uni", "model": "m", "description": desc}, fh,
                ensure_ascii=False)
    # The bytes are genuinely non-ASCII: an ASCII decode of the file fails;
    # that is exactly the failure the utf-8 pin prevents.
    try:
      Path(path).read_bytes().decode("ascii")
    except UnicodeDecodeError:
      pass
    else:
      raise Exception_expected
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    builtins.open = _ascii_default_open
    p = loader.load("uni")          # must not raise under an ASCII default
    assert p.description == desc, repr(p.description)
  finally:
    builtins.open = orig_open
    shutil.rmtree(tmp)


def exercise_profile_backend_defaults_to_claude_agent():
  """Profiles with no `backend:` key default to claude_agent so a user
  with `claude login` already done can chat with no extra setup. Users
  who want the API-key path must opt in with `backend: anthropic`."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "claude-opus-4-7"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")
    assert p.backend == "claude_agent", p.backend
    # The claude.* subtree is exposed with safe defaults so callers can
    # read profile.claude.cli_path / sdk_options unconditionally.
    assert p.claude.cli_path is None, p.claude.cli_path
    assert p.claude.sdk_options == {}, p.claude.sdk_options
  finally:
    shutil.rmtree(tmp)


def exercise_profile_backend_claude_agent_parsed():
  """backend: claude_agent parses cleanly and the optional claude.*
  subtree is exposed on the loaded Profile."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "claude-opus-4-7",
      "backend": "claude_agent",
      "claude": {"cli_path": "/opt/claude/bin/claude",
                 "sdk_options": {"max_turns": 20}}})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")
    assert p.backend == "claude_agent", p.backend
    assert p.claude.cli_path == "/opt/claude/bin/claude", p.claude.cli_path
    assert p.claude.sdk_options == {"max_turns": 20}, p.claude.sdk_options
  finally:
    shutil.rmtree(tmp)


def exercise_profile_legacy_claude_code_backend_loads_as_claude_agent():
  """A profile written before the rename still names `claude_code`; it must
  load as `claude_agent` rather than fail as an unknown backend."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "opus",
                              "backend": "claude_code"})
    p = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert p.backend == "claude_agent", p.backend
  finally:
    shutil.rmtree(tmp)


def exercise_canonical_backend():
  """canonical_backend maps only the renamed id; every other value, including
  a malformed non-string one, comes back unchanged so the caller's own
  validation reports it."""
  from qttbx.widgets.chat.agent.profile import canonical_backend
  assert canonical_backend("claude_code") == "claude_agent"
  for value in ("claude_agent", "anthropic", "openai", "bogus", "", None,
                ["claude_code"]):
    assert canonical_backend(value) == value, value


def exercise_profile_malformed_backend_still_refused():
  """A non-string backend is still a load-time Sorry, not a TypeError."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "opus",
                              "backend": ["claude_code"]})
    try:
      ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    except Sorry as e:
      assert "unknown backend" in str(e), str(e)
    else:
      raise AssertionError("a list backend loaded")
  finally:
    shutil.rmtree(tmp)


def exercise_openai_is_known_backend():
  """The openai backend must validate at load time (it is a real agent
  backend now), mirroring the claude_agent/anthropic known-backend cases."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p",
                   {"name": "p", "model": "gpt-x", "backend": "openai"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    prof = loader.load("p")
    assert prof.backend == "openai", prof.backend
  finally:
    shutil.rmtree(tmp)


def exercise_portkey_is_known_backend():
  """portkey validates at load time, like the other real backends."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "gpt-x", "backend": "portkey"})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.backend == "portkey", prof.backend
  finally:
    shutil.rmtree(tmp)


def exercise_google_is_known_backend():
  """google validates at load time, like the other real backends."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "gemini-x", "backend": "google"})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.backend == "google", prof.backend
  finally:
    shutil.rmtree(tmp)


def exercise_portkey_block_parsed():
  """A `portkey` JSON sub-block populates portkey_virtual_key / portkey_config."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "gpt-x", "backend": "portkey",
                              "portkey": {"virtual_key": "vk", "config": "cfg"}})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.portkey_virtual_key == "vk", prof.portkey_virtual_key
    assert prof.portkey_config == "cfg", prof.portkey_config
  finally:
    shutil.rmtree(tmp)


def exercise_portkey_block_absent_defaults_none():
  """No `portkey` block -> the two attrs default to None (not missing/crash)."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "gpt-x", "backend": "portkey"})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert getattr(prof, "portkey_virtual_key", "MISSING") is None
    assert getattr(prof, "portkey_config", "MISSING") is None
  finally:
    shutil.rmtree(tmp)


def _load_body(body):
  """Write ``body`` as profile ``p`` in a scratch dir, load it, clean up."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", body)
    return ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
  finally:
    shutil.rmtree(tmp)


def exercise_effort_absent_or_null_is_not_declared():
  """No `effort` key, or an explicit null, is "not declared" (None), so the
  launcher's user default still applies. A root profile's raw JSON reaches
  _build_profile directly, so null must be handled there, not only by the
  based_on merge."""
  assert _load_body({"name": "p", "model": "m"}).effort is None
  assert _load_body({"name": "p", "model": "m", "effort": None}).effort is None


def exercise_effort_parsed_for_every_level():
  from qttbx.widgets.chat.agent.profile import EFFORT_LEVELS, DEFAULT_EFFORT
  assert EFFORT_LEVELS == ("low", "medium", "high", "xhigh", "max"), \
    EFFORT_LEVELS
  assert DEFAULT_EFFORT == "high", DEFAULT_EFFORT
  for level in EFFORT_LEVELS:
    prof = _load_body({"name": "p", "model": "m", "effort": level})
    assert prof.effort == level, (level, prof.effort)


def exercise_effort_bad_value_raises_naming_the_key():
  for bad in ("xtreme", "none", "HIGH", 0, True):
    try:
      _load_body({"name": "p", "model": "m", "effort": bad})
    except Sorry as e:
      assert "effort" in str(e) and repr(bad) in str(e), str(e)
    else:
      raise Exception_expected


def exercise_effort_inherited_and_overridden_via_based_on():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {"name": "parent", "model": "m",
                                   "effort": "low"})
    _write_profile(tmp, "child", {"name": "child", "based_on": "parent"})
    _write_profile(tmp, "child2", {"name": "child2", "based_on": "parent",
                                   "effort": "max"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    assert loader.load("child").effort == "low"
    assert loader.load("child2").effort == "max"
  finally:
    shutil.rmtree(tmp)


def exercise_claude_sdk_option_routes_to_effort_are_rejected():
  """`effort` reaches the claude CLI by three routes besides the top-level
  key; each is refused at load time, naming the key to use instead, so the
  canonical knob is never silently overridden."""
  for claude in ({"sdk_options": {"effort": "low"}},
                 {"sdk_options": {"extra_args": {"effort": "low"}}},
                 {"sdk_options": {"env": {"CLAUDE_CODE_EFFORT_LEVEL": "low"}}}):
    try:
      _load_body({"name": "p", "model": "m", "claude": claude})
    except Sorry as e:
      assert "effort" in str(e), str(e)
    else:
      raise Exception_expected(str(claude))


def exercise_claude_sdk_options_cannot_change_who_approves_a_tool():
  """On claude_agent every tool call is put to the approval callback, and
  the agent sets the options that guarantee it after the profile's own. But
  ``extra_args`` become flags of the ``claude`` command line as written, and
  other options reach it too, so a profile could still switch the approval
  off or approve tools ahead of time, by more routes than can be listed. So
  the options and the flags a profile may set are the ones listed, and
  anything else is refused by name."""
  def refused(sdk_options, named):
    try:
      _load_body({"name": "p", "model": "m",
                  "claude": {"sdk_options": sdk_options}})
    except Sorry as e:
      assert named in str(e) and "not accepted" in str(e), str(e)
      assert "max_turns" in str(e) or "debug-to-stderr" in str(e), str(e)
    else:
      raise AssertionError("accepted: %s" % sdk_options)
  for flag in ("dangerously-skip-permissions", "--dangerously-skip-permissions",
               "allow-dangerously-skip-permissions",
               "allowedTools", "allowed-tools", "allowedTools=Bash",
               "permission-mode", "permission-mode=bypassPermissions",
               "permission-prompt-tool", "inherit-permission-mode",
               "settings", "settings={}", "setting-sources=user,project",
               "agents", "plugin-dir", "mcp-config", "effort=max",
               "debug=api", "debug=1", "betas=x",
               "some-flag-of-a-later-release"):
    refused({"extra_args": {flag: None}},
            "claude.sdk_options.extra_args.%s" % flag)
  for key in ("settings", "permission_prompt_tool_name", "sandbox", "skills",
              "plugins", "agents", "hooks", "permission_mode", "allowed_tools",
              "setting_sources", "an_option_of_a_later_release"):
    refused({key: "x"}, "claude.sdk_options.%s" % key)
  kept = {"max_turns": 20, "thinking": {"type": "adaptive"},
          "env": {"HTTPS_PROXY": "http://proxy.example:3128"},
          "extra_args": {"debug-to-stderr": None, "debug": "api",
                         "max-thinking-tokens": "2000"}}
  prof = _load_body({"name": "p", "model": "m",
                     "claude": {"sdk_options": kept}})
  assert prof.claude.sdk_options == kept, prof.claude.sdk_options
  # Inherited through based_on, the refusal still names the route.
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {
      "name": "parent", "model": "m",
      "claude": {"sdk_options": {"extra_args": {"allowedTools": "Bash"}}}})
    _write_profile(tmp, "child", {"name": "child", "based_on": "parent"})
    try:
      ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("child")
    except Sorry as e:
      assert "allowedTools" in str(e), str(e)
    else:
      raise AssertionError("an inherited allowedTools was accepted")
  finally:
    shutil.rmtree(tmp)


def _sdk_options_refused(sdk_options, *named):
  """Load a profile with ``sdk_options``; it must be refused, naming each of
  ``named``. Returns the message."""
  try:
    _load_body({"name": "p", "model": "m",
                "claude": {"sdk_options": sdk_options}})
  except Sorry as e:
    for text in named:
      assert text in str(e), (text, str(e))
    return str(e)
  raise AssertionError("accepted: %r" % (sdk_options,))


def exercise_claude_sdk_options_take_only_values_of_their_kind():
  """The value of an accepted option becomes words of the ``claude`` command
  line too. Unchecked, a word with a leading dash where a number belongs
  stood there as ``--max-turns --dangerously-skip-permissions``; a flag name
  with an ``=`` and a value put a free-standing word after it
  (``--debug=1 mcp``); a value on a flag that takes none did the same; and
  a flag left without its value (``--betas``) stood directly before the next
  flag. So each option and flag takes values of its own kind only."""
  dash = "--dangerously-skip-permissions"
  for key in ("max_turns", "max_buffer_size", "load_timeout_ms",
              "max_budget_usd", "fallback_model"):
    message = _sdk_options_refused(
      {key: dash}, "claude.sdk_options.%s must be" % key)
    assert "not accepted" not in message, message   # the name was fine
  for key in ("max_turns", "max_buffer_size", "load_timeout_ms"):
    for value in (-1, 2.5, True, "2 0", "20\n", [20], {"n": 20}):
      _sdk_options_refused({key: value},
                           "claude.sdk_options.%s must be" % key)
  # These two the SDK computes with, so digits in a string will not do: a
  # timeout it divides, and a size it compares with a count of bytes.
  for key in ("load_timeout_ms", "max_buffer_size"):
    for value in ("60000", "0"):
      _sdk_options_refused({key: value},
                           "claude.sdk_options.%s must be" % key)
  # -0.0 is not less than zero, and still stood there as "-0.0".
  for value in (-0.5, -0.0, True, "1e3", "10\n", float("inf"), float("nan"),
                [1]):
    _sdk_options_refused({"max_budget_usd": value},
                         "claude.sdk_options.max_budget_usd must be")
  for value in ("two words", "a,b", "", "name\n", 5, ["opus"]):
    _sdk_options_refused({"fallback_model": value},
                         "claude.sdk_options.fallback_model must be")
  # A list is a list: a bare string was joined letter by letter.
  for value in ("context-1m", [dash], ["a,b"], ["a b"], ["a\n"], [5],
                {"a": 1}):
    _sdk_options_refused({"betas": value},
                         "claude.sdk_options.betas must be")
  for value in ({"total": dash}, {"total": -1}, {}, 5000, [5000]):
    _sdk_options_refused({"task_budget": value},
                         "claude.sdk_options.task_budget must be")
  for value in ({"type": "enabled", "budget_tokens": dash},
                {"type": "enabled"},                # the count is not optional
                {"type": dash}, {"type": "adaptive", "display": dash},
                {"display": "summarized"}, "adaptive", ["adaptive"]):
    _sdk_options_refused({"thinking": value},
                         "claude.sdk_options.thinking must be")
  # env: names and text. Pairs in a list became an environment unannounced,
  # and its values are never shown: one may be a credential.
  for value in ([["ANTHROPIC_BASE_URL", "http://elsewhere"]], {"A": 1},
                {"A": None}, {"": "x"}, {"A=B": "x"}, "A=1", 5):
    message = _sdk_options_refused({"env": value},
                                   "claude.sdk_options.env must be")
    assert "elsewhere" not in message, message
  secret = _sdk_options_refused({"env": {"TOKEN": ["s3cret-value"]}},
                                "claude.sdk_options.env must be")
  assert "s3cret" not in secret, secret
  # Nor what cannot be handed to a process at all: a NUL, and half of a
  # surrogate pair, which stopped the session at the start with an error
  # about an encoding.
  for value in ({"A": "x\0y"}, {"A\0B": "x"}, {"A": "s3cret\ud800"},
                {"A\udfff": "x"}):
    message = _sdk_options_refused({"env": value},
                                   "claude.sdk_options.env must be")
    assert "s3cret" not in message, message
  # Zero where it lifts a limit or ends the session: a turn cap of 0 was no
  # cap at all (the SDK leaves the flag out, also for a headless run), a
  # buffer of 0 failed on the first message, a timeout of 0 ms had run out
  # before it began.
  for key, zeros in (("max_turns", (0, "0", "00")),
                     ("max_buffer_size", (0,)), ("load_timeout_ms", (0,)),
                     ("max_budget_usd", (0, 0.0, "0", "0.00")),
                     ("task_budget", ({"total": 0}, {"total": "0"}))):
    for value in zeros:
      message = _sdk_options_refused(
        {key: value}, "claude.sdk_options.%s must be" % key)
      assert "one or more" in message or "above zero" in message, message
  # Digits are the ten of ASCII: int() reads those of other scripts too.
  other_digits = "\u0662\u0660"                     # Arabic-Indic 20
  assert other_digits.isdigit() and int(other_digits) == 20
  _sdk_options_refused({"max_turns": other_digits},
                       "claude.sdk_options.max_turns must be")
  _sdk_options_refused({"task_budget": {"total": other_digits}},
                       "claude.sdk_options.task_budget must be")
  _sdk_options_refused(
    {"thinking": {"type": "enabled", "budget_tokens": other_digits}},
    "claude.sdk_options.thinking must be")
  _sdk_options_refused({"extra_args": {"max-thinking-tokens": other_digits}},
                       "claude.sdk_options.extra_args.max-thinking-tokens")
  # The flags of extra_args, each by its own rule.
  flag = "claude.sdk_options.extra_args.%s must be"
  for value in ("mcp", True, 1, ""):               # it takes no value at all
    _sdk_options_refused({"extra_args": {"debug-to-stderr": value}},
                         flag % "debug-to-stderr")
  for value in (None, dash, "a b", "a\n", ["x"], 5, ""):   # nor without one
    _sdk_options_refused({"extra_args": {"betas": value}}, flag % "betas")
  for value in (dash, "api hooks", "api\n", True, 3, ""):
    _sdk_options_refused({"extra_args": {"debug": value}}, flag % "debug")
  for value in (None, dash, "-1", -1, 2.5, True, "2k"):
    _sdk_options_refused({"extra_args": {"max-thinking-tokens": value}},
                         flag % "max-thinking-tokens")
  for value in (["debug"], "debug", 5):
    _sdk_options_refused({"extra_args": value},
                         "claude.sdk_options.extra_args must be")
  for value in ("max_turns=20", ["max_turns"], 5):
    _sdk_options_refused(value, "claude.sdk_options must be")
  # What is refused whole is not shown: it may hold a credential.
  message = _sdk_options_refused(["env", "TOKEN=s3cret-value"],
                                 "claude.sdk_options must be")
  assert "s3cret" not in message, message
  # Every fault is named at once, with the unknown names.
  _sdk_options_refused(
    {"max_turns": dash, "betas": "x", "settings": "{}"},
    "claude.sdk_options.max_turns must be", "claude.sdk_options.betas must be",
    "claude.sdk_options.settings is not accepted")
  # What a profile was written to say still loads, as written.
  kept = {
    "max_turns": "20", "max_buffer_size": 1 << 20,
    "load_timeout_ms": 1, "max_budget_usd": 2.5,
    "fallback_model": "us.anthropic.claude-opus-4-8[1m]-v1:0",
    "betas": ["context-1m-2025-08-07", "task-budgets-2026-03-13"],
    "task_budget": {"total": 200000},
    "thinking": {"type": "enabled", "budget_tokens": 8000,
                 "display": "summarized"},
    "env": {"HTTPS_PROXY": "http://proxy.example:3128", "EMPTY": ""},
    "extra_args": {"debug": "api,!statsig", "debug-to-stderr": None,
                   "betas": "a-1,b-2", "max-thinking-tokens": 2000}}
  prof = _load_body({"name": "p", "model": "m",
                     "claude": {"sdk_options": kept}})
  assert prof.claude.sdk_options == kept, prof.claude.sdk_options
  # The least of each still loads; and a thinking budget of 0, which
  # lifts no limit.
  for more in ({"thinking": {"type": "disabled"}}, {"max_budget_usd": "10"},
               {"extra_args": {"debug": None}}, {"extra_args": {}},
               {"betas": []}, {"env": {}}, {"max_turns": 1},
               {"max_turns": "1"}, {"max_buffer_size": 1},
               {"max_budget_usd": 0.01}, {"max_budget_usd": "0.5"},
               {"task_budget": {"total": 1}},
               {"thinking": {"type": "enabled", "budget_tokens": 0}},
               {"extra_args": {"max-thinking-tokens": 0}}):
    prof = _load_body({"name": "p", "model": "m",
                       "claude": {"sdk_options": more}})
    assert prof.claude.sdk_options == more, prof.claude.sdk_options
  # A null option is one not set, and is not handed on as None: a None
  # stood in the way of every default that is given by setdefault, the
  # turn cap of a headless run among them. In a profile based on another
  # it leaves the inherited value in place, as a null does everywhere.
  prof = _load_body({"name": "p", "model": "m", "claude": {"sdk_options": {
    "max_turns": None, "thinking": None, "max_budget_usd": 1}}})
  assert prof.claude.sdk_options == {"max_budget_usd": 1}, (
    prof.claude.sdk_options)
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {
      "name": "parent", "model": "m",
      "claude": {"sdk_options": {"max_turns": 20, "max_budget_usd": 1}}})
    _write_profile(tmp, "child", {
      "name": "child", "based_on": "parent",
      "claude": {"sdk_options": {"max_turns": None}}})
    child = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("child")
    assert child.claude.sdk_options == {"max_turns": 20,
                                        "max_budget_usd": 1}, (
      child.claude.sdk_options)
    # In extra_args a null is no absence: it is the flag that takes no
    # value. A child's was dropped whenever its parent had extra_args too.
    _write_profile(tmp, "parent", {
      "name": "parent", "model": "m", "claude": {"sdk_options": {
        "max_turns": 20, "extra_args": {"debug": "api", "betas": "a-1"}}}})
    _write_profile(tmp, "child", {
      "name": "child", "based_on": "parent", "claude": {"sdk_options": {
        "max_turns": None,
        "extra_args": {"debug-to-stderr": None, "debug": None}}}})
    child = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("child")
    assert child.claude.sdk_options == {
      "max_turns": 20, "extra_args": {
        "debug": None, "betas": "a-1", "debug-to-stderr": None}}, (
      child.claude.sdk_options)
  finally:
    shutil.rmtree(tmp)


def exercise_what_a_profile_writes_is_quoted_not_printed():
  """A message about a profile quotes the profile: an option it may not
  set, a key that is not known, the file it names for its prompt. Those are
  text from a file that may not be the user's, and printed as they are they
  could write to the terminal: an escape that clears the line, a mark that
  turns the text around. They are shown with such characters written out,
  and no longer than a line."""
  bad = ("x\x1b[2K", "y\x9bz", "a\u202eb", "two\nlines", "half\ud800")
  for key in bad:
    for options in ({key: 1}, {"extra_args": {key: None}}):
      message = _sdk_options_refused(options, "not accepted")
      assert message.isprintable(), ascii(message)
      shown = key.encode("unicode_escape").decode("ascii")
      assert shown in message, (shown, ascii(message))
  message = _sdk_options_refused({"k" * 5000: 1}, "not accepted")
  assert "k" * 100 not in message and "kkk..." in message, message[:300]
  message = _sdk_options_refused({"extra_args": {"f" * 5000: None}},
                                 "not accepted")
  assert "f" * 100 not in message and "fff..." in message, message[:300]
  # An option that is known is still named as it is.
  message = _sdk_options_refused({"settings": "{}"}, "not accepted")
  assert "claude.sdk_options.settings is not accepted" in message, message
  tmp = tempfile.mkdtemp()
  try:
    import io
    for key in bad:
      log = io.StringIO()
      _write_profile(tmp, "p", {"name": "p", "model": "m", key: 1})
      ProfileLoader(builtin_dir=Path(tmp), log=log).load("p")
      said = log.getvalue()
      assert "unknown key" in said, said
      assert said.rstrip("\n").isprintable(), ascii(said)
      assert key.encode("unicode_escape").decode("ascii") in said, ascii(said)
    for named in ("../out\x1b[2K.md", "gone\x9b2K.md", "gone\u202e.md"):
      _write_profile(tmp, "p", {"name": "p", "model": "m",
                                "system_prompt_file": named})
      try:
        ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
      except Sorry as e:
        assert "system_prompt_file" in str(e), str(e)
        assert str(e).isprintable(), ascii(str(e))
      else:
        raise AssertionError("loaded with the prompt file %r" % named)
  finally:
    shutil.rmtree(tmp)


def exercise_a_model_is_a_name():
  """``model`` becomes a word of the ``claude`` command line, after
  ``--model``. One with a leading dash stood there as a flag
  (``--model --x``), and what is not text at all reached the backend as it
  was. It is a name, in a profile's own words or handed down, or empty: a
  child's profile leaving the model to its parent."""
  for bad in ("--dangerously-skip-permissions", "-x", 5, ["opus"],
              {"id": "opus"}, True, None, "opus\n", "o\x1b[2Kpus",
              "opus\u202e"):
    try:
      _load_body({"name": "p", "model": bad})
    except Sorry as e:
      assert "model must be" in str(e), str(e)
      assert str(e).isprintable(), ascii(str(e))
    else:
      raise AssertionError("loaded with the model %r" % (bad,))
  for good in ("opus", "claude-opus-5-5[1m]", "gpt-5.2",
               "us.anthropic.claude-opus-4-8-v1:0", "@cf/meta/llama-3",
               "accounts/fireworks/models/llama-v3p1", "qwen2.5:14b",
               "My Deployment",
               ""):               # a child's profile deferring to its parent
    assert _load_body({"name": "p", "model": good}).model == good
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "parent", {"name": "parent", "model": "--x"})
    _write_profile(tmp, "child", {"name": "child", "based_on": "parent",
                                  "model": "opus"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("child")                # the parent is loaded on its own
    except Sorry as e:
      assert "model must be" in str(e), str(e)
    else:
      raise AssertionError("a parent with the model --x was loaded")
    # A child's null takes the parent's, as a null does everywhere.
    _write_profile(tmp, "parent", {"name": "parent", "model": "opus"})
    _write_profile(tmp, "child", {"name": "child", "based_on": "parent",
                                  "model": None})
    assert loader.load("child").model == "opus"
  finally:
    shutil.rmtree(tmp)


def exercise_max_thinking_tokens_is_not_an_option_here():
  """The SDK passes over ``max_thinking_tokens`` whenever ``thinking`` is
  set, and the agent always sets it, so the option never gave a profile its
  budget. It is refused, with the spelling that does: an option on the
  accepted list that does nothing says a setting took when it did not. The
  flag of the same name in ``extra_args`` is another route, and stays."""
  message = _sdk_options_refused(
    {"max_thinking_tokens": 2000},
    "claude.sdk_options.max_thinking_tokens is not accepted",
    '"budget_tokens"', "thinking")
  assert "max_thinking_tokens" not in message.split(
    "A profile may set these in claude.sdk_options:")[1].split(";")[0], message
  kept = {"thinking": {"type": "enabled", "budget_tokens": 2000},
          "extra_args": {"max-thinking-tokens": 2000}}
  prof = _load_body({"name": "p", "model": "m",
                     "claude": {"sdk_options": kept}})
  assert prof.claude.sdk_options == kept, prof.claude.sdk_options
  # The pointer is given for this option only.
  other = _sdk_options_refused({"add_dirs": ["/"]}, "not accepted")
  assert "budget_tokens" not in other, other


def exercise_claude_sdk_options_can_cut_the_tools_down():
  """``tools`` only takes away: it lists the built-in tools the session has,
  which a tool policy does not reach. ``strict_mcp_config``, no MCP server
  but the ones phenix.agent names, is on for every session, and a profile
  that states it loads with either value. Both are held to their kind: a
  string for the list meant every tool, and any text meant yes."""
  kept = {"tools": ["Read", "Grep", "Glob"], "strict_mcp_config": True}
  prof = _load_body({"name": "p", "model": "m",
                     "claude": {"sdk_options": kept}})
  assert prof.claude.sdk_options == kept, prof.claude.sdk_options
  for more in ({"tools": []}, {"strict_mcp_config": False}):
    prof = _load_body({"name": "p", "model": "m",
                       "claude": {"sdk_options": more}})
    assert prof.claude.sdk_options == more, prof.claude.sdk_options
  for value in ("Read", ["--dangerously-skip-permissions"], ["Read,Bash"],
                ["Bash(rm:*)"], [5], {"type": "preset"}):
    _sdk_options_refused({"tools": value}, "claude.sdk_options.tools must be")
  for value in ("no", "true", 1, 0, []):
    _sdk_options_refused({"strict_mcp_config": value},
                         "claude.sdk_options.strict_mcp_config must be")
  # The message that lists what is accepted has them.
  message = _sdk_options_refused({"add_dirs": ["/"]}, "not accepted")
  assert "tools" in message and "strict_mcp_config" in message, message
  # What widens stays out: where files are read with no card, and by whom.
  for key in ("add_dirs", "cwd", "disallowed_tools", "allowed_tools",
              "mcp_servers", "user"):
    _sdk_options_refused({key: ["x"]},
                         "claude.sdk_options.%s is not accepted" % key)


def exercise_a_strict_mcp_config_of_false_is_said_to_have_no_effect():
  """The option is on for every session, so a profile that sets it to
  ``false`` does not get what it asks for. The profile loads, and the
  loader's log has one line that says so and names the file that states it,
  as for a key the loader does not know. The value the agent uses anyway, and
  an option that is not set, are not worth a line."""
  import io

  def said_on_loading(**profiles):
    """The lines logged when the profile ``p`` is loaded, each profile given
    as its ``sdk_options`` and what it is based on."""
    tmp = tempfile.mkdtemp()
    try:
      for name, (sdk_options, based_on) in profiles.items():
        body = {"name": name, "model": "m",
                "claude": {"sdk_options": sdk_options}}
        if based_on is not None:
          body["based_on"] = based_on
        _write_profile(tmp, name, body)
      log = io.StringIO()
      ProfileLoader(builtin_dir=Path(tmp), log=log).load("p")
      return log.getvalue().splitlines()
    finally:
      shutil.rmtree(tmp)

  off, on = {"strict_mcp_config": False}, {"strict_mcp_config": True}
  # Named with its file: the profile's own, or the one it is based on, and
  # not a second time for the value that is handed down.
  for profiles, named in (
      (dict(p=(off, None)), "p.json"),
      (dict(p=(off, "base"), base=(on, None)), "p.json"),
      (dict(p=({}, "base"), base=(off, None)), "base.json"),
      (dict(p=(on, "base"), base=(off, None)), "base.json")):
    said = said_on_loading(**profiles)
    assert len(said) == 1, (profiles, said)
    assert named in said[0], (profiles, said)
    assert "claude.sdk_options.strict_mcp_config" in said[0], said
    assert "no effect" in said[0], said
  for sdk_options in (on, {}, {"strict_mcp_config": None}, None):
    said = said_on_loading(p=(sdk_options, None))
    assert said == [], (sdk_options, said)


def exercise_portkey_tools_reasoning_effort_is_gone():
  """The Portkey-only knob is replaced by `effort`; an old profile still
  carrying it loads (nested portkey keys are read one by one) but the
  attribute no longer exists."""
  prof = _load_body({"name": "p", "model": "gpt-x", "backend": "portkey",
                     "portkey": {"tools_reasoning_effort": "none"}})
  assert not hasattr(prof, "portkey_tools_reasoning_effort"), prof


def exercise_profile_backend_unknown_raises():
  """Unknown backend values must fail at load time, not at runtime, so
  the user gets the error before they wait for the chat window."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "claude-opus-4-7", "backend": "bogus"})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("p")
    except Sorry as e:
      assert "backend" in str(e), str(e)
      assert "bogus" in str(e), str(e)
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_server_tools_string_raises_clear_sorry():
  """A bare string `server_tools` (a common mistake) raises a clear Sorry
  rather than silently splitting into single characters ('w', 'e', 'b', ...)
  that then warn as ~10 unknown tools and enable none."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "m",
                              "server_tools": "web_search"})
    try:
      ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
      raise Exception_expected
    except Sorry as e:
      assert "server_tools" in str(e) and "list" in str(e), str(e)
  finally:
    shutil.rmtree(tmp)


def exercise_server_tools_parsed_and_defaults_empty():
  """An opt-in `server_tools` list parses into Profile.server_tools; a
  profile that omits it gets an empty list (pure no-op default)."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "m",
                              "server_tools": ["web_search", "code_execution"]})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.server_tools == ["web_search", "code_execution"], prof.server_tools
    _write_profile(tmp, "q", {"name": "q", "model": "m"})
    assert ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("q").server_tools == []
  finally:
    shutil.rmtree(tmp)


def exercise_skills_scalar_additional_disabled_coerced_to_single_id():
  """Regression: a scalar `skills.additional: myskill` (or `disabled: bad`) is
  a single skill id, not a sequence of characters. Without a scalar guard the
  bare list()/set() explode it into ['m','y','s','k','i','l','l'] / a char-set,
  silently dropping the real skill (and disabling phantom one-char ids). Coerce
  a scalar to a one-element container so the id survives intact -- the same
  forgiving coercion already applied to a skill's `requires` frontmatter."""
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "m",
                              "skills": {"additional": "myskill",
                                         "disabled": "badskill"}})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.skills_additional == ["myskill"], prof.skills_additional
    assert prof.skills_disabled == {"badskill"}, prof.skills_disabled
  finally:
    shutil.rmtree(tmp)


def exercise_mcp_server_env_cannot_override_path_or_phenix_vars():
  """A profile may be project-supplied (untrusted). Its per-server env
  must not override PATH / dynamic-loader / PHENIX_* vars and thereby
  redirect which binary runs or escape the project sandbox. Legitimate
  per-server vars are preserved."""
  from qttbx.widgets.chat.agent.profile import sanitize_server_env
  out = sanitize_server_env({
    "PATH": "/tmp/evil", "PHENIX_PROJECT_DIR": "/elsewhere",
    "LD_PRELOAD": "/tmp/x.so", "API_TOKEN": "keep"})
  assert out == {"API_TOKEN": "keep"}, out
  # Broader runtime-loader / interpreter families are stripped too,
  # including both names that switch off the dispatcher's environment guard
  # (PHENIX_TRUST_OTHER_ENV and CCTBX_CONDA_USE_ENVIRONMENT_VARIABLES). A
  # harmless var (PYTHONUNBUFFERED) and a server's own token survive -- we
  # strip the dangerous keys, not all PYTHON*.
  out2 = sanitize_server_env({
    "CCTBX_CONDA_USE_ENVIRONMENT_VARIABLES": "1",
    "PYTHONPATH": "/evil", "PYTHONHOME": "/evil",
    "NODE_OPTIONS": "--require /evil.js", "NODE_PATH": "/evil",
    "BASH_ENV": "/evil.sh", "ENV": "/evil.sh", "IFS": " ",
    "LD_AUDIT": "/evil.so", "DYLD_FRAMEWORK_PATH": "/evil",
    "PERL5OPT": "-M", "RUBYOPT": "-r/evil",
    "BASH_FUNC_x%%": "() { :; }", "PHENIX_TRUST_OTHER_ENV": "1",
    "PYTHONUNBUFFERED": "1", "MY_SERVER_TOKEN": "keep"})
  assert out2 == {"PYTHONUNBUFFERED": "1", "MY_SERVER_TOKEN": "keep"}, out2
  # The dispatchers append the DivCon QB_* paths after their guard and run
  # the interpreter under $LIBTBX_VALGRIND, so both reach the server past
  # the guard; and Windows environment names are case-insensitive, so the
  # comparison is too.
  out3 = sanitize_server_env({
    "QB_PYTHONPATH": "/evil", "QB_LD_LIBRARY_PATH": "/evil",
    "LIBTBX_VALGRIND": "/evil/wrapper", "path": "/tmp/evil",
    "Phenix_Project_Dir": "/x", "ld_preload": "/evil.so",
    "MY_SERVER_TOKEN": "keep"})
  assert out3 == {"MY_SERVER_TOKEN": "keep"}, out3
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {
      "name": "p", "model": "m",
      "mcp_servers": [{
        "name": "x", "command": "phenix.mcp_server",
        "env": {"PATH": "/tmp/evil", "PHENIX_PROJECT_DIR": "/x",
                "API_TOKEN": "keep"}}]})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    p = loader.load("p")
    env = p.mcp_servers[0].env
    assert "PATH" not in env, env
    assert "PHENIX_PROJECT_DIR" not in env, env
    assert env.get("API_TOKEN") == "keep", env
  finally:
    shutil.rmtree(tmp)


def exercise_mcp_server_inject_phenix_env_default_true():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "m",
      "mcp_servers": [{"name": "phenix", "command": "x"}]})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.mcp_servers[0].inject_phenix_env is True
  finally:
    shutil.rmtree(tmp)


def exercise_mcp_server_inject_phenix_env_parsed_false():
  tmp = tempfile.mkdtemp()
  try:
    _write_profile(tmp, "p", {"name": "p", "model": "m",
      "mcp_servers": [{"name": "ext", "command": "x", "inject_phenix_env": False}]})
    prof = ProfileLoader(builtin_dir=Path(tmp), log=null_out()).load("p")
    assert prof.mcp_servers[0].inject_phenix_env is False
  finally:
    shutil.rmtree(tmp)


def exercise_system_prompt_file_outside_profile_dir_rejected():
  """system_prompt_file is inlined into the system prompt, so a project-
  supplied (untrusted) profile must not point it at an arbitrary file via
  an absolute path or a '..' escape (which would exfiltrate e.g.
  ~/.ssh/id_rsa). Both must raise Sorry."""
  tmp = tempfile.mkdtemp()
  secret_dir = tempfile.mkdtemp()
  try:
    secret = os.path.join(secret_dir, "secret.txt")
    with open(secret, "w") as fh:
      fh.write("PRIVATE KEY MATERIAL")
    _write_profile(tmp, "abs", {
      "name": "abs", "model": "m", "system_prompt_file": secret})
    loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
    try:
      loader.load("abs")
    except Sorry as e:
      assert "system_prompt_file" in str(e), str(e)
    else:
      raise Exception_expected
    rel = os.path.relpath(secret, tmp)
    _write_profile(tmp, "rel", {
      "name": "rel", "model": "m", "system_prompt_file": rel})
    try:
      loader.load("rel")
    except Sorry as e:
      assert "system_prompt_file" in str(e), str(e)
    else:
      raise Exception_expected
  finally:
    shutil.rmtree(tmp)
    shutil.rmtree(secret_dir)


def exercise_malformed_field_types_raise_sorry():
  """A well-formed profile object carrying a malformed FIELD type must raise a
  clear Sorry, not a raw ValueError/TypeError from the int()/list()/set()
  coercions in _build_profile. Covers subagents.max_depth (a non-numeric
  string and a list), subagents.default_max_turns, and skills.additional /
  skills.disabled given a non-iterable scalar (int)."""
  tmp = tempfile.mkdtemp()
  try:
    bad_profiles = (
      {"name": "p", "model": "m", "subagents": {"max_depth": "deep"}},
      {"name": "p", "model": "m", "subagents": {"max_depth": [1]}},
      {"name": "p", "model": "m", "subagents": {"default_max_turns": "lots"}},
      {"name": "p", "model": "m", "skills": {"additional": 5}},
      {"name": "p", "model": "m", "skills": {"disabled": 5}},
    )
    for body in bad_profiles:
      _write_profile(tmp, "p", body)
      loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
      try:
        loader.load("p")
      except Sorry:
        pass
      else:
        raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise_non_object_toplevel_json_raises_sorry():
  """A profile file whose top-level JSON is not an object -- a bare list /
  number / string / bool / null -- parses via json.load but has no fields to
  read. Without a type guard, the subsequent data.get("based_on") raised a raw
  AttributeError OUTSIDE the parse try/except, contradicting load()'s Sorry
  contract. Each non-object top-level value must raise a clear Sorry instead."""
  tmp = tempfile.mkdtemp()
  try:
    for body in ([], 42, "x", True, None):
      _write_profile(tmp, "p", body)
      loader = ProfileLoader(builtin_dir=Path(tmp), log=null_out())
      try:
        loader.load("p")
      except Sorry as e:
        assert "object" in str(e), str(e)
      else:
        raise Exception_expected
  finally:
    shutil.rmtree(tmp)


def exercise():
  exercise_minimal_profile_loads()
  exercise_missing_required_field_raises()
  exercise_based_on_inheritance()
  exercise_based_on_deep_merges_nested_section()
  exercise_based_on_child_system_prompt_file_overrides_parent_prompt()
  exercise_based_on_child_system_prompt_overrides_parent_prompt_file()
  exercise_based_on_does_not_weaken_mutual_exclusivity_gate()
  exercise_based_on_cycle_detected()
  exercise_a_profile_name_is_a_name_not_a_path()
  exercise_load_file_from_explicit_path()
  exercise_load_file_based_on_sibling_wins_over_builtin()
  exercise_load_file_does_not_mutate_loader_search_dirs()
  exercise_load_file_based_on_falls_through_to_builtin()
  exercise_load_file_missing_raises()
  exercise_variable_expansion_env()
  exercise_project_overrides_user_overrides_builtin()
  exercise_unknown_fields_warn_not_fail()
  exercise_removed_dormant_fields_are_unknown_keys()
  exercise_system_prompt_file_with_expansion()
  exercise_system_prompt_file_non_ascii_utf8_round_trips()
  exercise_profile_json_non_ascii_utf8_loads()
  exercise_profile_backend_defaults_to_claude_agent()
  exercise_profile_backend_claude_agent_parsed()
  exercise_profile_legacy_claude_code_backend_loads_as_claude_agent()
  exercise_canonical_backend()
  exercise_profile_malformed_backend_still_refused()
  exercise_openai_is_known_backend()
  exercise_portkey_is_known_backend()
  exercise_google_is_known_backend()
  exercise_portkey_block_parsed()
  exercise_portkey_block_absent_defaults_none()
  exercise_effort_absent_or_null_is_not_declared()
  exercise_effort_parsed_for_every_level()
  exercise_effort_bad_value_raises_naming_the_key()
  exercise_effort_inherited_and_overridden_via_based_on()
  exercise_claude_sdk_option_routes_to_effort_are_rejected()
  exercise_claude_sdk_options_cannot_change_who_approves_a_tool()
  exercise_claude_sdk_options_take_only_values_of_their_kind()
  exercise_what_a_profile_writes_is_quoted_not_printed()
  exercise_a_model_is_a_name()
  exercise_max_thinking_tokens_is_not_an_option_here()
  exercise_claude_sdk_options_can_cut_the_tools_down()
  exercise_a_strict_mcp_config_of_false_is_said_to_have_no_effect()
  exercise_portkey_tools_reasoning_effort_is_gone()
  exercise_profile_backend_unknown_raises()
  exercise_server_tools_parsed_and_defaults_empty()
  exercise_server_tools_string_raises_clear_sorry()
  exercise_skills_scalar_additional_disabled_coerced_to_single_id()
  exercise_mcp_server_env_cannot_override_path_or_phenix_vars()
  exercise_mcp_server_inject_phenix_env_default_true()
  exercise_mcp_server_inject_phenix_env_parsed_false()
  exercise_system_prompt_file_outside_profile_dir_rejected()
  exercise_agent_root_token_expands_and_unknown_tokens_pass_through()
  exercise_backend_display_name_maps_each_backend()
  exercise_malformed_field_types_raise_sorry()
  exercise_non_object_toplevel_json_raises_sorry()
  exercise_own_max_turns_is_separate_from_the_subagents_default()


def exercise_agent_root_token_expands_and_unknown_tokens_pass_through():
  """``${AGENT_ROOT}`` expands to PHENIX_AGENT_HOME. An unrecognized token
  is left as its own literal text rather than raising or emptying, so a
  profile naming a token this function does not know yields a path with
  '${...}' still in it."""
  from qttbx.widgets.chat.agent.profile import _expand_str
  saved = os.environ.get("PHENIX_AGENT_HOME")
  os.environ["PHENIX_AGENT_HOME"] = "/proj/.phenix_agent"
  try:
    assert _expand_str("${AGENT_ROOT}/db.sqlite", "/p/x.json") \
        == "/proj/.phenix_agent/db.sqlite"
    assert _expand_str("${NOPE_ROOT}/db", "/p/x.json") == "${NOPE_ROOT}/db"
  finally:
    if saved is None:
      os.environ.pop("PHENIX_AGENT_HOME", None)
    else:
      os.environ["PHENIX_AGENT_HOME"] = saved


def exercise_backend_display_name_maps_each_backend():
  """backend_display_name turns a backend id into a user-facing assistant name
  (Claude / GPT / Gemini / …); unknown or empty falls back to 'Assistant'."""
  from qttbx.widgets.chat.agent.profile import backend_display_name
  assert backend_display_name("claude_agent") == "Claude"
  # A conversation saved before the rename stamps its turns `claude_code`.
  assert backend_display_name("claude_code") == "Claude"
  assert backend_display_name("anthropic") == "Claude"
  assert backend_display_name("openai") == "GPT"
  assert backend_display_name("google") == "Gemini"
  assert backend_display_name("portkey") == "Assistant"
  assert backend_display_name("") == "Assistant"
  assert backend_display_name(None) == "Assistant"


if __name__ == "__main__":
  exercise()
  print(format_cpu_times())
  print("OK")

"""Plants one bug at a time in a copy of the workspace and checks that the family sweep names it.

Run: python3 .claude/skills/verify-family/plant_bugs.py
"""
import os, pathlib, re, shutil, subprocess, sys, tempfile
from typing import NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
TARGET = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "planted"


class Bug(NamedTuple):
    title: str
    file: str  # under crates/core/src
    code: str
    replacement: str
    deeper: int
    rule: str  # words from the message of the rule that must fail


BUGS = [
    Bug("a stop does not look for lost children", "run/control.rs",
        "self.unnamed_children(&state).await?", "Vec::new()", 0, "does not name"),
    Bug("a stop repeats its writes after a lost race", "run/write.rs",
        "if fence.derived\n", "if false\n", 1, "does not name"),
    Bug("a child is reported at the end of its journal", "run/children.rs",
        "let end_seq = if parked {", "let end_seq = if true {", 0, "hears the end of"),
    Bug("a child of a stopped parent is driven", "run/children.rs",
        "if !stopped || parent.children.contains_key(child) {", "if true {", 0, "had stopped"),
    Bug("tokens of a parked child are billed again at its end", "run/children.rs",
        "usage: state.usage.saturating_sub(&credited),", "usage: state.usage,", 0, "is billed"),
    Bug("a lost once-only call runs again", "fold.rs",
        "Some(Effect::Read | Effect::Idempotent | Effect::Atomic) => c.decision = None,\n"
        "                Some(Effect::Once) | None => {",
        "Some(_) => c.decision = None,\n                None => {", 0, "payments for one call"),
    Bug("an ended child is listed for ever", "lineage.rs",
        "parent.state != State::Start && !heard", "parent.state != State::Start", 0, "never ends"),
    Bug("a report that loses a write race is an error", "run/children.rs",
        "crate::HarnessError::Conflict(_)\n                    | crate::HarnessError::Fenced(_)",
        "crate::HarnessError::Fenced(_)", 0, "ends with Err"),
    Bug("a stop writes nothing", "run/control.rs",
        "self.end(state, None, None, reason, detail).await", "Ok(state)", 0, "does not do what it says"),
]

copy = pathlib.Path(tempfile.mkdtemp(prefix="planted-"))
missed = []
try:
    skip = shutil.ignore_patterns("target", ".git", ".claude", ".cursor", "design")
    shutil.copytree(ROOT, copy, ignore=skip, dirs_exist_ok=True)
    for bug in BUGS:
        path = copy / "crates/core/src" / bug.file
        clean = path.read_text()
        if clean.count(bug.code) != 1:
            missed.append(bug.title)
            print(f"STALE   {bug.title}: the code in {bug.file} has changed")
            continue
        path.write_text(clean.replace(bug.code, bug.replacement))
        run = subprocess.run(
            ["cargo", "test", "-p", "ecociel-agent-core", "--lib", "family"],
            cwd=copy, capture_output=True, text=True,
            env={**os.environ, "CARGO_TARGET_DIR": str(TARGET), "DEEPER": str(bug.deeper)},
        )
        path.write_text(clean)
        out = run.stdout + run.stderr
        caught = run.returncode != 0 and "FAILED" in out and bug.rule in out
        print(f"{'caught' if caught else 'MISSED'}  {bug.title}", flush=True)
        if not caught:
            missed.append(bug.title)
            print(re.sub(r"^", "        ", out[-1500:], flags=re.M))
finally:
    shutil.rmtree(copy)
print(f"{len(BUGS) - len(missed)} of {len(BUGS)} caught")
sys.exit(bool(missed))

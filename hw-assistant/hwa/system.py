"""The ONLY place that touches the machine.

Safety model
  * The LLM never supplies a command string. Tools map to entries in COMMANDS - fixed argv tuples.
  * subprocess is always called with a list and shell=False, stdin closed, a timeout, a scrubbed env.
  * Binaries are resolved from fixed system directories (never $PATH), so a poisoned PATH cannot swap them.
  * File reads are restricted to a regex allow-list under /proc, /sys and /etc/os-release.
  * The only privileged command is `dmidecode -t memory`, run through `sudo -n` with a sudoers rule that
    pins the exact arguments (see scripts/install_sudoers.sh). The agent process itself is never root.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class CommandSpec:
    binary: str
    args: tuple[str, ...] = ()
    needs_root: bool = False


COMMANDS: dict[str, CommandSpec] = {
    "lscpu": CommandSpec("lscpu"),
    "lsblk": CommandSpec("lsblk", ("-J", "-b", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN,RM")),
    "lspci": CommandSpec("lspci", ("-mm", "-nn")),
    "uname": CommandSpec("uname", ("-srm",)),
    "nvidia_smi": CommandSpec("nvidia-smi", ("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")),
    "dmidecode_memory": CommandSpec("dmidecode", ("-t", "memory"), needs_root=True),
}

SAFE_DIRS = ("/usr/sbin", "/usr/bin", "/sbin", "/bin", "/usr/local/sbin", "/usr/local/bin")
SAFE_ENV = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LC_ALL": "C", "LANG": "C"}
TIMEOUT = 8

READ_ALLOW = [re.compile(p) for p in (
    r"^/proc/(meminfo|cpuinfo|version)$",
    r"^/proc/sys/kernel/osrelease$",
    r"^/etc/os-release$",
    r"^/sys/class/dmi/id/(sys_vendor|product_name|product_version|board_vendor|board_name|bios_vendor|bios_version|bios_date|chassis_type)$",
    r"^/sys/class/power_supply/[A-Za-z0-9_.-]+/(type|status|capacity|energy_full|energy_full_design|energy_now|charge_full|charge_full_design|charge_now|cycle_count|technology|manufacturer|model_name)$",
    r"^/sys/class/net/[A-Za-z0-9_.-]+/operstate$",
)]
LIST_ALLOW = [re.compile(p) for p in (r"^/sys/class/power_supply$", r"^/sys/class/net$", r"^/sys/class/net/[A-Za-z0-9_.-]+$")]
# NB: serial numbers, UUIDs and MAC addresses are deliberately NOT readable.


@dataclass
class CmdResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    reason: str = "ok"        # ok | missing | permission | timeout | error


def resolve_binary(name: str, dirs=SAFE_DIRS) -> str | None:
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _is_permission_problem(text: str) -> bool:
    t = text.lower()
    return any(s in t for s in ("permission denied", "password is required", "not allowed to execute",
                                "may not run sudo", "must be root", "not in the sudoers", "a terminal is required"))


def build_argv(key: str, euid: int | None = None) -> list[str] | None:
    """Exact argv that would be executed for a tool key (also used to print the sudoers rule)."""
    spec = COMMANDS[key]
    path = resolve_binary(spec.binary)
    if path is None:
        return None
    argv = [path, *spec.args]
    if spec.needs_root and (os.geteuid() if euid is None else euid) != 0:
        sudo = resolve_binary("sudo")
        if sudo is None:
            return None
        argv = [sudo, "-n", *argv]          # -n: never prompt; fail fast if not pre-authorised
    return argv


class SystemContext:
    """Real machine access. Tests substitute FakeContext with the same interface."""

    def __init__(self, root: str = "/"):
        self.root = root

    # ---- commands ----
    def has_command(self, key: str) -> bool:
        return resolve_binary(COMMANDS[key].binary) is not None

    def run(self, key: str) -> CmdResult:
        if key not in COMMANDS:                      # defence in depth: unknown key can never execute
            raise ValueError(f"command not allow-listed: {key}")
        argv = build_argv(key)
        if argv is None:
            return CmdResult(False, reason="missing")
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=TIMEOUT, shell=False,
                               stdin=subprocess.DEVNULL, env=SAFE_ENV, check=False)
        except subprocess.TimeoutExpired:
            return CmdResult(False, reason="timeout")
        except OSError as e:
            return CmdResult(False, stderr=str(e), reason="error")
        if p.returncode == 0:
            return CmdResult(True, p.stdout, p.stderr)
        reason = "permission" if _is_permission_problem(p.stderr + p.stdout) else "error"
        return CmdResult(False, p.stdout, p.stderr, reason)

    # ---- files ----
    def _real(self, path: str) -> str:
        return os.path.join(self.root, path.lstrip("/"))

    def can_read(self, path: str) -> bool:
        return self.read(path) is not None

    def read(self, path: str) -> str | None:
        if ".." in path or not any(rx.match(path) for rx in READ_ALLOW):
            raise PermissionError(f"path not allow-listed: {path}")
        try:
            with open(self._real(path), "r", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def listdir(self, path: str) -> list[str]:
        if ".." in path or not any(rx.match(path) for rx in LIST_ALLOW):
            raise PermissionError(f"path not allow-listed: {path}")
        try:
            return sorted(os.listdir(self._real(path)))
        except OSError:
            return []


def sudoers_rule(user: str) -> str:
    """The exact line to install; derived from the same resolver the runtime uses so the paths always match."""
    argv = build_argv("dmidecode_memory", euid=0)
    if argv is None:
        raise RuntimeError("dmidecode not found; install it first (e.g. `sudo apt install dmidecode`)")
    return (f"# Managed by hw-assistant: lets {user} run ONE read-only command as root, with fixed arguments.\n"
            f"{user} ALL=(root) NOPASSWD: {' '.join(argv)}\n")

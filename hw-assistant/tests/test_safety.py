import subprocess

import pytest

import hwa.system as S
from hwa.system import CmdResult, SystemContext


def test_unknown_command_never_executes(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(ValueError):
        SystemContext().run("dmidecode; rm -rf /")
    with pytest.raises(ValueError):
        SystemContext().run("bash")


def test_subprocess_is_called_without_shell_with_list_argv_and_scrubbed_env(monkeypatch):
    seen = {}
    def fake_run(argv, **kw):
        seen.update(argv=argv, **kw)
        return subprocess.CompletedProcess(argv, 0, "ok", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(S, "resolve_binary", lambda name, dirs=S.SAFE_DIRS: f"/usr/bin/{name}")
    r = SystemContext().run("lsblk")
    assert r.ok and isinstance(seen["argv"], list) and seen["shell"] is False
    assert seen["env"]["PATH"] == "/usr/sbin:/usr/bin:/sbin:/bin" and seen["timeout"] and seen["stdin"] == subprocess.DEVNULL


def test_privileged_command_goes_through_sudo_n_with_pinned_args(monkeypatch):
    monkeypatch.setattr(S, "resolve_binary", lambda name, dirs=S.SAFE_DIRS: f"/usr/sbin/{name}")
    argv = S.build_argv("dmidecode_memory", euid=1000)
    assert argv == ["/usr/sbin/sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"]
    assert S.build_argv("dmidecode_memory", euid=0) == ["/usr/sbin/dmidecode", "-t", "memory"]
    assert S.build_argv("lscpu", euid=1000) == ["/usr/sbin/lscpu"]          # only dmidecode ever gets sudo
    assert [k for k, v in S.COMMANDS.items() if v.needs_root] == ["dmidecode_memory"]


def test_sudoers_rule_pins_exact_command(monkeypatch):
    monkeypatch.setattr(S, "resolve_binary", lambda name, dirs=S.SAFE_DIRS: f"/usr/sbin/{name}")
    rule = S.sudoers_rule("ayush")
    assert "ayush ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory\n" in rule and "ALL=(root) NOPASSWD: ALL" not in rule


def test_permission_failure_is_classified(monkeypatch):
    monkeypatch.setattr(S, "resolve_binary", lambda name, dirs=S.SAFE_DIRS: f"/usr/sbin/{name}")
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: subprocess.CompletedProcess(argv, 1, "", "sudo: a password is required"))
    r = SystemContext().run("dmidecode_memory")
    assert not r.ok and r.reason == "permission"


def test_timeout_is_handled(monkeypatch):
    def boom(argv, **k):
        raise subprocess.TimeoutExpired(argv, 1)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(S, "resolve_binary", lambda name, dirs=S.SAFE_DIRS: "/usr/bin/lscpu")
    assert SystemContext().run("lscpu").reason == "timeout"


@pytest.mark.parametrize("path", ["/etc/shadow", "/etc/passwd", "/root/.ssh/id_rsa", "/proc/self/environ",
                                  "/sys/class/dmi/id/product_serial", "/sys/class/dmi/id/product_uuid",
                                  "/proc/meminfo/../../etc/shadow", "/sys/class/net/wlan0/address", "/proc/1/cmdline"])
def test_file_reads_are_allow_listed(ctx, path):
    with pytest.raises(PermissionError):
        ctx.read(path)


def test_listdir_is_allow_listed(ctx):
    with pytest.raises(PermissionError):
        ctx.listdir("/etc")


def test_real_machine_smoke():
    """Runs the real runner against whatever this machine has (skips tools that are missing)."""
    ctx = SystemContext()
    if ctx.has_command("uname"):
        r = ctx.run("uname")
        assert r.ok and r.stdout.startswith("Linux")
    assert "MemTotal" in (ctx.read("/proc/meminfo") or "MemTotal")

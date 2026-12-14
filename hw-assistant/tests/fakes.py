"""Deterministic stand-in for the machine: fixture command outputs + a fake sysfs tree."""
import pathlib

from hwa.system import CmdResult, SystemContext

FIX = pathlib.Path(__file__).parent / "fixtures"


def fx(name):
    return (FIX / name).read_text()


def build_root(tmp: pathlib.Path, battery=True) -> pathlib.Path:
    def w(rel, text):
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    w("proc/meminfo", fx("meminfo.txt"))
    w("etc/os-release", fx("os-release"))
    for k, v in dict(sys_vendor="LENOVO", product_name="20XW00AAUS", product_version="ThinkPad X1 Carbon Gen 9",
                     bios_version="N32ET80W", bios_date="05/10/2023", board_name="20XW00AAUS", bios_vendor="LENOVO").items():
        w(f"sys/class/dmi/id/{k}", v + "\n")
    w("sys/class/dmi/id/product_serial", "SECRET-SERIAL\n")           # must never be reachable
    if battery:
        for k, v in dict(type="Battery", capacity="82", status="Discharging", energy_full="48000000",
                         energy_full_design="52000000", cycle_count="312", technology="Li-poly").items():
            w(f"sys/class/power_supply/BAT0/{k}", v + "\n")
    w("sys/class/power_supply/AC/type", "Mains\n")
    w("sys/class/net/wlp0s20f3/operstate", "up\n"); (tmp / "sys/class/net/wlp0s20f3/wireless").mkdir(parents=True, exist_ok=True)
    w("sys/class/net/enp3s0/operstate", "down\n")
    w("sys/class/net/lo/operstate", "unknown\n")
    return tmp


class FakeContext(SystemContext):
    def __init__(self, root, outputs: dict[str, CmdResult]):
        super().__init__(str(root))
        self.outputs, self.calls = outputs, []

    def has_command(self, key):
        return key in self.outputs and self.outputs[key].reason != "missing"

    def run(self, key):
        self.calls.append(key)
        return self.outputs.get(key, CmdResult(False, reason="missing"))


def default_outputs(dmidecode="dmidecode_memory.txt"):
    out = {"lscpu": CmdResult(True, fx("lscpu.txt")), "lsblk": CmdResult(True, fx("lsblk.json")),
           "lspci": CmdResult(True, fx("lspci.txt")), "uname": CmdResult(True, "Linux 6.8.0-45-generic x86_64\n"),
           "nvidia_smi": CmdResult(True, fx("nvidia_smi.txt"))}
    out["dmidecode_memory"] = CmdResult(True, fx(dmidecode)) if dmidecode else CmdResult(False, "sudo: a password is required", reason="permission")
    return out

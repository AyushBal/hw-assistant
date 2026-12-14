"""Tool registry: what the LLM may call, with JSON-schema'd arguments, caching and graceful degradation.

Every handler returns a ToolResult dict:
  {"tool", "status": ok|partial|unavailable|permission_denied|error, "data": {...}, "notes": [...], "source": "..."}
Handlers never raise and never return free-form text for the model to guess from.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import parsers as P

ToolResult = dict[str, Any]


def _res(tool, status, data=None, notes=None, source=""):
    return {"tool": tool, "status": status, "data": data or {}, "notes": notes or [], "source": source}


# ----------------------------------------------------------------- handlers
def h_cpu(ctx, args):
    r = ctx.run("lscpu")
    if r.ok:
        return _res("get_cpu_info", "ok", P.parse_lscpu(r.stdout), source="lscpu")
    txt = ctx.read("/proc/cpuinfo")
    if txt:
        return _res("get_cpu_info", "partial", P.parse_cpuinfo_fallback(txt), ["lscpu unavailable; limited data from /proc/cpuinfo"], "/proc/cpuinfo")
    return _res("get_cpu_info", "unavailable", notes=["neither lscpu nor /proc/cpuinfo readable"])


def h_memory(ctx, args):
    txt = ctx.read("/proc/meminfo")
    if not txt:
        return _res("get_memory_info", "unavailable", notes=["/proc/meminfo not readable"])
    return _res("get_memory_info", "ok", P.parse_meminfo(txt),
                ["total_gib is what the OS can use; it is a little below the physical RAM installed (firmware/GPU reservations)."], "/proc/meminfo")


def h_memory_slots(ctx, args):
    r = ctx.run("dmidecode_memory")
    if r.ok:
        info = P.parse_dmidecode_memory(r.stdout)
        if not info["slots"]:
            return _res("get_memory_slots", "unavailable", notes=["dmidecode returned no memory devices (virtual machine or unsupported firmware?)"], source="dmidecode")
        info["upgrade"] = P.analyze_upgrade(info)
        if not args.get("include_empty_slots", True):
            info["slots"] = [s for s in info["slots"] if s["installed"]]
        return _res("get_memory_slots", "ok", info, source="dmidecode")
    notes = {"permission": ["dmidecode needs root. Slot count, memory type/speed and the maximum supported capacity cannot be determined. "
                            "Fix: run scripts/install_sudoers.sh once (adds a pinned, read-only sudo rule)."],
             "missing": ["dmidecode is not installed (e.g. `sudo apt install dmidecode`). Slot count and maximum capacity are unknown."],
             "timeout": ["dmidecode timed out."]}.get(r.reason, [f"dmidecode failed: {r.stderr.strip()[:200]}"])
    mem = P.parse_meminfo(ctx.read("/proc/meminfo") or "")
    status = "permission_denied" if r.reason == "permission" else "unavailable"
    return _res("get_memory_slots", status, {"os_visible_total_gib": mem.get("total_gib")}, notes, "dmidecode")


def h_storage(ctx, args):
    r = ctx.run("lsblk")
    if not r.ok:
        return _res("get_storage_devices", "unavailable", notes=[f"lsblk {r.reason}"])
    try:
        data = P.parse_lsblk(r.stdout)
    except (ValueError, KeyError) as e:
        return _res("get_storage_devices", "error", notes=[f"could not parse lsblk output: {e}"])
    dev = args.get("device")
    if dev:
        data["disks"] = [d for d in data["disks"] if d["name"] == dev]
        if not data["disks"]:
            return _res("get_storage_devices", "unavailable", notes=[f"no disk named {dev}"], source="lsblk")
    return _res("get_storage_devices", "ok", data, source="lsblk")


def h_gpu(ctx, args):
    r = ctx.run("lspci")
    if not r.ok:
        return _res("get_gpu_info", "unavailable", notes=[f"lspci {r.reason}; install pciutils"])
    gpus = P.gpus_from_lspci(P.parse_lspci(r.stdout))
    notes = []
    if ctx.has_command("nvidia_smi"):
        n = ctx.run("nvidia_smi")
        if n.ok:
            smi = P.parse_nvidia_smi(n.stdout)
            for g in gpus:
                for s in smi:
                    if "nvidia" in g["vendor"].lower():
                        g["vram_mib"], g["driver"] = s["vram_mib"], s["driver"]
    if not any("vram_mib" in g for g in gpus):
        notes.append("Dedicated video memory (VRAM) size is only known for NVIDIA GPUs with nvidia-smi; integrated GPUs share system RAM.")
    return _res("get_gpu_info", "ok" if gpus else "unavailable", {"gpus": gpus}, notes or (["no GPU found via lspci"] if not gpus else []), "lspci")


def h_os(ctx, args):
    data = P.parse_os_release(ctx.read("/etc/os-release") or "")
    u = ctx.run("uname")
    if u.ok:
        parts = u.stdout.split()
        if len(parts) >= 3:
            data.update(kernel=parts[1], machine=parts[2])
    return _res("get_os_info", "ok" if data.get("pretty_name") or data.get("kernel") else "unavailable", data, source="os-release,uname")


def h_system(ctx, args):
    names = ["sys_vendor", "product_name", "product_version", "board_name", "bios_vendor", "bios_version", "bios_date"]
    data = {n: (ctx.read(f"/sys/class/dmi/id/{n}") or "").strip() or None for n in names}
    return _res("get_system_info", "ok" if data["product_name"] or data["sys_vendor"] else "unavailable", data,
                [] if data["product_name"] else ["DMI data not exposed (virtual machine or non-x86 board)."], "/sys/class/dmi/id")


def h_battery(ctx, args):
    bats = []
    for entry in ctx.listdir("/sys/class/power_supply"):
        base = f"/sys/class/power_supply/{entry}"
        if (ctx.read(f"{base}/type") or "").strip() != "Battery":
            continue
        files = {k: ctx.read(f"{base}/{k}") or "" for k in (
            "capacity", "status", "energy_full", "energy_full_design", "charge_full", "charge_full_design",
            "cycle_count", "technology", "manufacturer", "model_name")}
        bats.append({"name": entry, **P.battery_from_sysfs(files)})
    if not bats:
        return _res("get_battery_info", "unavailable", {"batteries": []}, ["No battery reported (desktop, or the kernel does not expose one)."])
    return _res("get_battery_info", "ok", {"batteries": bats}, source="/sys/class/power_supply")


def h_network(ctx, args):
    ifs = []
    for name in ctx.listdir("/sys/class/net"):
        if name == "lo":
            continue
        kind = "wifi" if "wireless" in ctx.listdir(f"/sys/class/net/{name}") else "wired/other"
        ifs.append({"interface": name, "type": kind, "state": (ctx.read(f"/sys/class/net/{name}/operstate") or "").strip() or None})
    pci = []
    r = ctx.run("lspci")
    if r.ok:
        pci = P.network_from_lspci(P.parse_lspci(r.stdout))
    return _res("get_network_adapters", "ok" if ifs or pci else "unavailable", {"interfaces": ifs, "pci_adapters": pci}, source="sysfs,lspci")


# ----------------------------------------------------------------- registry
@dataclass
class Tool:
    name: str
    description: str
    handler: Callable
    properties: dict = field(default_factory=dict)
    available: Callable = lambda ctx: True
    ttl: float | None = None        # None = cache for the whole session; seconds otherwise

    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": [], "additionalProperties": False}


TOOLS: list[Tool] = [
    Tool("get_cpu_info", "CPU model, architecture, physical cores, threads, max clock, cache, virtualization support.", h_cpu,
         available=lambda c: c.has_command("lscpu") or c.can_read("/proc/cpuinfo")),
    Tool("get_memory_info", "RAM the operating system currently sees: total and available GiB, swap. Fast, needs no privileges.", h_memory,
         available=lambda c: c.can_read("/proc/meminfo"), ttl=10),
    Tool("get_memory_slots", "Physical RAM layout from firmware: slots used/free, module sizes, DDR type, speed, and the MAXIMUM capacity the board "
         "supports, plus a computed upgrade analysis. Use for any RAM upgrade/expansion/slot question. May be unavailable without root.",
         h_memory_slots, {"include_empty_slots": {"type": "boolean", "description": "Include empty slots in the output (default true)."}},
         available=lambda c: c.has_command("dmidecode_memory")),
    Tool("get_storage_devices", "Physical disks: size, model, SSD vs HDD, NVMe vs SATA/USB interface, partitions and mount points.", h_storage,
         {"device": {"type": "string", "pattern": "^[a-z0-9]{2,16}$", "description": "Optional disk name such as nvme0n1 or sda."}},
         available=lambda c: c.has_command("lsblk")),
    Tool("get_gpu_info", "Graphics adapters (integrated and discrete) with vendor/model; VRAM and driver for NVIDIA when nvidia-smi exists.", h_gpu,
         available=lambda c: c.has_command("lspci")),
    Tool("get_os_info", "Linux distribution, version, kernel release and machine architecture.", h_os),
    Tool("get_system_info", "Laptop manufacturer, model, board name, BIOS vendor/version/date.", h_system,
         available=lambda c: c.can_read("/sys/class/dmi/id/product_name") or c.can_read("/sys/class/dmi/id/sys_vendor")),
    Tool("get_battery_info", "Battery charge percent, status, health (full vs design capacity), cycle count.", h_battery, ttl=30),
    Tool("get_network_adapters", "Network interfaces (Wi-Fi/wired), link state and the PCI network adapters.", h_network, ttl=30),
]


def validate_args(tool: Tool, args: Any) -> str | None:
    """Strict validation: unknown keys, wrong types, enum/pattern violations are all rejected."""
    if not isinstance(args, dict):
        return "arguments must be an object"
    for k, v in args.items():
        spec = tool.properties.get(k)
        if spec is None:
            return f"unexpected argument '{k}'"
        if spec["type"] == "boolean" and not isinstance(v, bool):
            return f"'{k}' must be boolean"
        if spec["type"] == "string":
            if not isinstance(v, str) or len(v) > 64:
                return f"'{k}' must be a short string"
            if "pattern" in spec and not re.match(spec["pattern"], v):
                return f"'{k}' has an invalid format"
            if "enum" in spec and v not in spec["enum"]:
                return f"'{k}' must be one of {spec['enum']}"
    return None


class Registry:
    def __init__(self, ctx, clock=time.monotonic):
        self.ctx, self.clock = ctx, clock
        self.tools = {t.name: t for t in TOOLS}
        self.cache: dict[tuple, tuple[float, ToolResult]] = {}
        self.last_results: dict[str, ToolResult] = {}

    def available(self) -> list[Tool]:
        """Capability discovery: only tools with at least one usable data source are shown to the model."""
        out = []
        for t in self.tools.values():
            try:
                if t.available(self.ctx):
                    out.append(t)
            except Exception:
                pass
        return out

    def specs(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "parameters": t.schema()} for t in self.available()]

    def call(self, name: str, args: dict | None = None) -> ToolResult:
        args = args or {}
        tool = self.tools.get(name)
        if tool is None or tool not in self.available():
            return _res(name, "error", notes=[f"unknown or unavailable tool '{name}'. Available: {[t.name for t in self.available()]}"])
        err = validate_args(tool, args)
        if err:
            return _res(name, "error", notes=[f"invalid arguments: {err}"])
        key = (name, tuple(sorted(args.items())))
        hit = self.cache.get(key)
        if hit and (tool.ttl is None or self.clock() - hit[0] < tool.ttl):
            return hit[1]
        try:
            result = tool.handler(self.ctx, args)
        except Exception as e:      # a parser bug must not crash the chat
            result = _res(name, "error", notes=[f"internal error: {type(e).__name__}: {e}"])
        if result["status"] in ("ok", "partial"):
            self.cache[key] = (self.clock(), result)
        self.last_results[name] = result
        return result

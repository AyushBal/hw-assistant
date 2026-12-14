"""No-LLM mode: deterministic keyword router + templated answers.

Doubles as (a) a zero-dependency fallback, (b) a reference for what a correct answer looks like, and
(c) the baseline the LLM path is tested against."""
from __future__ import annotations

import re

INTENTS: list[tuple[str, list[str]]] = [
    ("ram_upgrade", [r"\b(upgrade|add|more|expand|expansion|slots?|max(imum)?|extra)\b.*\b(ram|memory)\b", r"\b(ram|memory)\b.*\b(upgrade|add|more|expand|slots?|max(imum)?)\b"]),
    ("ram", [r"\b(ram|memory|dimm)\b"]),
    ("storage", [r"\b(ssd|nvme|hdd|disk|storage|drive|sata|partition)s?\b"]),
    ("gpu", [r"\b(gpu|graphics?|video\s*card|nvidia|radeon|vram|geforce)\b"]),
    ("cpu", [r"\b(cpu|processor|cores?|threads?|clock|ghz)\b"]),
    ("battery", [r"\b(battery|charge|charging)\b"]),
    ("os", [r"\b(os|distro|distribution|kernel|ubuntu|fedora|debian|linux version|operating system)\b"]),
    ("system", [r"\b(model|manufacturer|vendor|bios|laptop|brand|make)\b"]),
    ("network", [r"\b(wi-?fi|wireless|network|ethernet|lan)\b"]),
    ("summary", [r"\b(everything|summary|specs?|overview|all)\b"]),
]
FOLLOWUP_CUE = re.compile(r"\b(it|its|that|this|those|them|their|and|also|else|how (fast|big|many|much|old)|speed|size|clock)\b")
TOOLS_FOR = {
    "ram_upgrade": ["get_memory_info", "get_memory_slots"], "ram": ["get_memory_info", "get_memory_slots"],
    "storage": ["get_storage_devices"], "gpu": ["get_gpu_info"], "cpu": ["get_cpu_info"], "battery": ["get_battery_info"],
    "os": ["get_os_info"], "system": ["get_system_info"], "network": ["get_network_adapters"],
    "summary": ["get_system_info", "get_cpu_info", "get_memory_info", "get_memory_slots", "get_storage_devices", "get_gpu_info", "get_os_info"],
}


def classify(text: str, last: str | None) -> str | None:
    t = text.lower()
    for intent, pats in INTENTS:
        if any(re.search(p, t) for p in pats):
            return intent
    if last and len(t.split()) <= 8 and FOLLOWUP_CUE.search(t):   # follow-up such as "how fast is it?"
        return last
    return None


def _n(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 0.05 else f"{x:.1f}"


def _size_gb(gb: float) -> str:
    return f"{_n(gb / 1000)} TB" if gb >= 950 else f"{_n(gb)} GB"


def _bad(r: dict) -> str | None:
    if r["status"] in ("ok", "partial"):
        return None
    return " ".join(r["notes"]) or "no data"


def fmt_ram(res: dict, detail: str, question: str) -> str:
    mem, slots = res["get_memory_info"], res["get_memory_slots"]
    if slots["status"] == "ok":
        u, s = slots["data"]["upgrade"], slots["data"]["slots"]
        mods = [m for m in s if m["installed"]]
        desc = f"{_n(u['installed_gib'])} GB of RAM"
        if mods:
            m0 = mods[0]
            spd = m0["configured_speed_mts"] or m0["speed_mts"]
            desc += f" ({len(mods)} × {_n(m0['size_gib'])} GB {m0['type'] or ''}{' @ ' + str(spd) + ' MT/s' if spd else ''})".replace("  ", " ")
        if detail == "speed" and mods:
            spd = mods[0]["configured_speed_mts"] or mods[0]["speed_mts"]
            return f"Your RAM runs at {spd} MT/s ({mods[0]['type']})." if spd else "The firmware does not report the memory speed."
        return f"You have {desc} in {u['used_slots']} of {u['total_slots']} slots."
    if mem["status"] == "ok":
        return (f"The OS sees about {_n(mem['data']['total_gib'])} GB of RAM ({_n(mem['data']['available_gib'])} GB currently available). "
                f"I can't tell the slot layout or module type: {_bad(slots)}")
    return f"I can't determine RAM details from system data. {_bad(mem)}"


def fmt_upgrade(res: dict, detail: str, question: str) -> str:
    slots, mem = res["get_memory_slots"], res["get_memory_info"]
    if slots["status"] != "ok":
        seen = f"The OS sees about {_n(mem['data']['total_gib'])} GB of RAM, but " if mem["status"] == "ok" else ""
        return f"{seen}I can't tell whether you can upgrade: {_bad(slots)}"
    u = slots["data"]["upgrade"]
    base = f"You have {_n(u['installed_gib'])} GB in {u['used_slots']} of {u['total_slots']} slots."
    if u["max_supported_gib"] is None:
        return f"{base} The firmware doesn't report a maximum capacity, so I can't say how much you could add."
    if not u["can_expand"]:
        return f"{base} The board supports up to {_n(u['max_supported_gib'])} GB, but {u['reason']}. {u['caveat']}"
    stick = u["largest_single_module_gib"]
    extra = f" (you have {u['free_slots']} free slots, so you could also split it across several smaller sticks)" if u["free_slots"] > 1 else ""
    return (f"{base} The board supports up to {_n(u['max_supported_gib'])} GB, so you can add up to {_n(u['headroom_gib'])} GB more - "
            f"e.g. a stick of up to {_n(stick)} GB{extra}. {u['caveat']}")


def fmt_storage(res: dict, detail: str, question: str) -> str:
    r = res["get_storage_devices"]
    if (b := _bad(r)):
        return f"I can't determine storage details: {b}"
    disks = r["data"]["disks"]
    if not disks:
        return "I don't see any physical disks."
    lines = [f"{d['name']}: {_size_gb(d['size_gb'])} {d['kind']}" + (f" ({d['model']})" if d["model"] else "") +
             (f" on {d['interface']}" if d["interface"] and d["kind"] != "NVMe SSD" else "") for d in disks]
    q = question.lower()
    if "nvme" in q:
        nv = [d for d in disks if d["kind"] == "NVMe SSD"]
        if nv:
            return f"Yes - {nv[0]['name']} is an NVMe SSD" + (f" ({nv[0]['model']})" if nv[0]["model"] else "") + ". All drives: " + "; ".join(lines) + "."
        return "No NVMe drive found. Drives: " + "; ".join(lines) + "."
    if "ssd" in q and not any("SSD" in d["kind"] for d in disks):
        return "I don't see an SSD - only: " + "; ".join(lines) + "."
    return "Storage: " + "; ".join(lines) + "."


def fmt_gpu(res, detail, question):
    r = res["get_gpu_info"]
    if (b := _bad(r)):
        return f"I can't find a GPU: {b}"
    parts = []
    for g in r["data"]["gpus"]:
        s = f"{g['vendor']} {g['device']}"
        if "vram_mib" in g:
            s += f" with {_n(g['vram_mib'] / 1024)} GB VRAM (driver {g['driver']})"
        parts.append(s)
    return "Graphics: " + "; ".join(parts) + "." + (" " + " ".join(r["notes"]) if r["notes"] else "")


def fmt_cpu(res, detail, question):
    r = res["get_cpu_info"]
    if (b := _bad(r)):
        return f"I can't determine CPU details: {b}"
    d = r["data"]
    if detail == "speed" and d.get("max_mhz"):
        return f"{d['model_name']} boosts up to {_n(d['max_mhz'] / 1000)} GHz."
    s = f"{d['model_name']}"
    if d.get("physical_cores"):
        s += f" - {d['physical_cores']} cores / {d['logical_cpus']} threads"
    if d.get("max_mhz"):
        s += f", up to {_n(d['max_mhz'] / 1000)} GHz"
    return s + "."


def fmt_battery(res, detail, question):
    r = res["get_battery_info"]
    if (b := _bad(r)):
        return f"I can't read a battery: {b}"
    out = []
    for b in r["data"]["batteries"]:
        s = f"{b['name']}: {b['percent']}% ({(b['status'] or 'unknown').lower()})"
        if b["health_percent"] is not None:
            s += f", health {b['health_percent']:g}% of design capacity"
        if b["cycle_count"]:
            s += f", {b['cycle_count']} charge cycles"
        out.append(s)
    return "Battery - " + "; ".join(out) + "."


def fmt_os(res, detail, question):
    r = res["get_os_info"]
    if (b := _bad(r)):
        return f"I can't determine the OS: {b}"
    d = r["data"]
    return f"{d.get('pretty_name') or 'Linux'}, kernel {d.get('kernel', 'unknown')} on {d.get('machine', 'unknown arch')}."


def fmt_system(res, detail, question):
    r = res["get_system_info"]
    if (b := _bad(r)):
        return f"I can't determine the machine model: {b}"
    d = r["data"]
    s = " ".join(x for x in (d["sys_vendor"], d["product_name"], d["product_version"]) if x)
    return f"{s}" + (f" (BIOS {d['bios_version']}, {d['bios_date']})" if d.get("bios_version") else "") + "."


def fmt_network(res, detail, question):
    r = res["get_network_adapters"]
    if (b := _bad(r)):
        return f"I can't determine network adapters: {b}"
    ifs = "; ".join(f"{i['interface']} ({i['type']}, {i['state']})" for i in r["data"]["interfaces"])
    pci = "; ".join(f"{p['vendor']} {p['device']}" for p in r["data"]["pci_adapters"])
    return "Network: " + ifs + (f". Adapters: {pci}." if pci else ".")


def fmt_summary(res, detail, question):
    keys = [("system", fmt_system), ("cpu", fmt_cpu), ("ram", fmt_ram), ("storage", fmt_storage), ("gpu", fmt_gpu), ("os", fmt_os)]
    return "\n".join(f"- {name.upper()}: {fn(res, '', '')}" for name, fn in keys)


FORMATTERS = {"ram": fmt_ram, "ram_upgrade": fmt_upgrade, "storage": fmt_storage, "gpu": fmt_gpu, "cpu": fmt_cpu,
              "battery": fmt_battery, "os": fmt_os, "system": fmt_system, "network": fmt_network, "summary": fmt_summary}
HELP = ("I can answer questions about this laptop's CPU, RAM (incl. upgrade options), storage, GPU, battery, OS, model and network. "
        "Try: 'How much RAM do I have?', 'Is my SSD NVMe?', 'Can I add more RAM?'")


class OfflineAssistant:
    def __init__(self, registry):
        self.reg, self.last = registry, None

    def ask(self, text: str) -> str:
        intent = classify(text, self.last)
        if intent is None:
            return HELP
        detail = "speed" if re.search(r"\b(fast|speed|mhz|ghz|mt/s|clock)\b", text.lower()) else ""
        self.last = intent if intent != "ram_upgrade" else "ram"
        avail = {t.name for t in self.reg.available()}
        res = {}
        for name in TOOLS_FOR[intent]:
            res[name] = self.reg.call(name) if name in avail else {"tool": name, "status": "unavailable", "data": {}, "notes": [f"{name} has no usable data source on this machine"]}
        return FORMATTERS[intent](res, detail, text)

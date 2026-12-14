"""Raw CLI/proc text -> small, normalised dicts. Pure functions: easy to unit-test against fixtures."""
from __future__ import annotations

import json
import re
import shlex

# ------------------------------------------------------------------ helpers
_UNIT = {"b": 1 / 1024**3, "kb": 1 / 1024**2, "kib": 1 / 1024**2, "mb": 1 / 1024, "mib": 1 / 1024,
         "gb": 1, "gib": 1, "tb": 1024, "tib": 1024}


def to_gib(text: str) -> float | None:
    """'16 GB' / '8192 MB' / '2 TB' -> GiB (dmidecode labels binary units as MB/GB)."""
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]+)\s*$", text or "")
    if not m or m.group(2).lower() not in _UNIT:
        return None
    return float(m.group(1)) * _UNIT[m.group(2).lower()]


def _kv(text: str, sep: str = ":") -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if sep in line:
            k, v = line.split(sep, 1)
            out.setdefault(k.strip(), v.strip())
    return out


# ------------------------------------------------------------------ CPU
def parse_lscpu(text: str) -> dict:
    kv = _kv(text)
    num = lambda k: int(kv[k]) if kv.get(k, "").isdigit() else None
    flo = lambda k: round(float(kv[k]), 1) if re.match(r"^\d+(\.\d+)?$", kv.get(k, "")) else None
    flags = set(kv.get("Flags", "").split())
    return {
        "model_name": kv.get("Model name"), "vendor": kv.get("Vendor ID"), "architecture": kv.get("Architecture"),
        "logical_cpus": num("CPU(s)"), "sockets": num("Socket(s)"), "cores_per_socket": num("Core(s) per socket"),
        "threads_per_core": num("Thread(s) per core"),
        "physical_cores": (num("Socket(s)") or 1) * num("Core(s) per socket") if num("Core(s) per socket") else None,
        "max_mhz": flo("CPU max MHz"), "min_mhz": flo("CPU min MHz"),
        "l2_cache": kv.get("L2 cache"), "l3_cache": kv.get("L3 cache"),
        "virtualization": kv.get("Virtualization") or ("VT-x" if "vmx" in flags else "AMD-V" if "svm" in flags else None),
        "features": sorted(f for f in ("avx", "avx2", "avx512f", "aes", "sse4_2") if f in flags),
    }


def parse_cpuinfo_fallback(text: str) -> dict:
    kv = _kv(text)
    return {"model_name": kv.get("model name"), "logical_cpus": text.count("\nprocessor") + (1 if text.startswith("processor") else 0) or None}


# ------------------------------------------------------------------ memory
def parse_meminfo(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+):\s+(\d+)\s*kB", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    g = lambda k: round(out[k] / 1024**2, 2) if k in out else None
    return {"total_gib": g("MemTotal"), "available_gib": g("MemAvailable"), "swap_total_gib": g("SwapTotal")}


SOLDERED_FORMS = {"row of chips", "chip", "die", "tsop", "soic", "bga"}
STANDARD_STICKS_GIB = [2, 4, 8, 16, 32, 64, 128]


def _speed(v: str | None) -> int | None:
    m = re.match(r"^(\d+)\s*(MT/s|MHz)", v or "")
    return int(m.group(1)) if m else None


def parse_dmidecode_memory(text: str) -> dict:
    arrays, devices = [], []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.splitlines() if l.strip() and not l.startswith("#")]
        if len(lines) < 2:
            continue
        title, kv = lines[1].strip(), _kv("\n".join(lines[2:]))
        if title == "Physical Memory Array":
            arrays.append({"location": kv.get("Location"), "use": kv.get("Use"), "ecc": kv.get("Error Correction Type"),
                           "max_capacity_gib": to_gib(kv.get("Maximum Capacity", "")),
                           "slots_reported": int(kv["Number Of Devices"]) if kv.get("Number Of Devices", "").isdigit() else None})
        elif title == "Memory Device":
            size_raw = kv.get("Size", "")
            installed = to_gib(size_raw) is not None
            devices.append({
                "slot": kv.get("Locator"), "installed": installed, "size_gib": to_gib(size_raw) if installed else None,
                "type": kv.get("Type") if installed else None, "form_factor": kv.get("Form Factor"),
                "speed_mts": _speed(kv.get("Speed")), "configured_speed_mts": _speed(kv.get("Configured Memory Speed") or kv.get("Configured Clock Speed")),
                "manufacturer": (kv.get("Manufacturer") or "").strip() or None if installed else None,
                "part_number": (kv.get("Part Number") or "").strip() or None if installed else None,
            })
    return {"arrays": arrays, "slots": devices}


def analyze_upgrade(info: dict) -> dict:
    """All the arithmetic happens HERE, in code - the LLM only has to read the result."""
    slots = info["slots"]
    installed_mods = [s for s in slots if s["installed"]]
    installed = round(sum(s["size_gib"] for s in installed_mods), 2)
    max_caps = [a["max_capacity_gib"] for a in info["arrays"] if a["max_capacity_gib"]]
    max_gib = round(sum(max_caps), 2) if max_caps else None
    total, used = len(slots), len(installed_mods)
    free = total - used
    soldered = bool(installed_mods) and all(
        (s["form_factor"] or "").lower() in SOLDERED_FORMS or (s["type"] or "").upper().startswith("LPDDR") for s in installed_mods)
    out = {"installed_gib": installed, "max_supported_gib": max_gib, "total_slots": total, "used_slots": used,
           "free_slots": free, "soldered_suspected": soldered, "can_expand": False, "headroom_gib": None,
           "largest_single_module_gib": None, "reason": None,
           "caveat": "Max capacity comes from firmware (SMBIOS) and is sometimes under-reported; check the manufacturer's spec sheet before buying."}
    if max_gib is None:
        out["reason"] = "firmware did not report a maximum capacity"
        return out
    out["headroom_gib"] = round(max(0.0, max_gib - installed), 2)
    if soldered and free == 0:
        out["reason"] = "memory appears to be soldered to the board, with no free slot"
    elif free <= 0:
        out["reason"] = "every slot is already populated; you could only replace modules with larger ones"
    elif out["headroom_gib"] <= 0:
        out["reason"] = "already at the maximum supported capacity"
    else:
        out["can_expand"] = True
        fits = [s for s in STANDARD_STICKS_GIB if s <= out["headroom_gib"]]
        out["largest_single_module_gib"] = fits[-1] if fits else None
    return out


# ------------------------------------------------------------------ storage
def parse_lsblk(text: str) -> dict:
    data = json.loads(text)
    disks = []
    for d in data.get("blockdevices", []):
        if d.get("type") not in ("disk",) or d["name"].startswith(("loop", "ram", "zram")):
            continue
        name, tran = d["name"], (d.get("tran") or "").lower() or None
        rota = str(d.get("rota")).lower() in ("1", "true")
        is_nvme = name.startswith("nvme") or tran == "nvme"
        kind = "NVMe SSD" if is_nvme else ("HDD" if rota else "SSD")
        parts = [{"name": c["name"], "size_gb": round(int(c["size"]) / 1e9, 1), "mountpoint": c.get("mountpoint")}
                 for c in d.get("children", []) if c.get("type") in ("part", "crypt", "lvm")]
        disks.append({"name": name, "kind": kind, "interface": "NVMe" if is_nvme else (tran.upper() if tran else None),
                      "model": (d.get("model") or "").strip() or None, "size_gb": round(int(d["size"]) / 1e9, 1),
                      "removable": str(d.get("rm")).lower() in ("1", "true"), "partitions": parts})
    return {"disks": disks}


# ------------------------------------------------------------------ PCI (GPU / network)
_ID = re.compile(r"\s*\[[0-9a-fA-F]{4}\]\s*$")


def parse_lspci(text: str) -> list[dict]:
    devs = []
    for line in text.splitlines():
        try:
            toks = shlex.split(line)
        except ValueError:
            continue
        if len(toks) < 4:
            continue
        clean = lambda s: _ID.sub("", s).strip()
        devs.append({"slot": toks[0], "class": clean(toks[1]), "vendor": clean(toks[2]), "device": clean(toks[3])})
    return devs


def gpus_from_lspci(devs: list[dict]) -> list[dict]:
    return [d for d in devs if any(k in d["class"] for k in ("VGA", "3D controller", "Display controller"))]


def network_from_lspci(devs: list[dict]) -> list[dict]:
    return [d for d in devs if any(k in d["class"] for k in ("Ethernet", "Network controller"))]


def parse_nvidia_smi(text: str) -> list[dict]:
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].isdigit():
            out.append({"name": parts[0], "vram_mib": int(parts[1]), "driver": parts[2]})
    return out


# ------------------------------------------------------------------ misc sysfs / os
def parse_os_release(text: str) -> dict:
    kv = {k: v.strip().strip('"') for k, v in _kv(text, "=").items()}
    return {"name": kv.get("NAME"), "version": kv.get("VERSION"), "pretty_name": kv.get("PRETTY_NAME"), "id": kv.get("ID")}


def battery_from_sysfs(files: dict[str, str]) -> dict:
    def num(k):
        v = files.get(k, "").strip()
        return int(v) if v.lstrip("-").isdigit() else None
    full = num("energy_full") or num("charge_full")
    design = num("energy_full_design") or num("charge_full_design")
    return {"percent": num("capacity"), "status": files.get("status", "").strip() or None,
            "health_percent": round(100 * full / design, 1) if full and design else None,
            "cycle_count": num("cycle_count"), "technology": files.get("technology", "").strip() or None,
            "manufacturer": files.get("manufacturer", "").strip() or None, "model": files.get("model_name", "").strip() or None}

from hwa import parsers as P
from tests.fakes import fx


def test_lscpu():
    d = P.parse_lscpu(fx("lscpu.txt"))
    assert d["model_name"].startswith("11th Gen Intel") and d["logical_cpus"] == 8
    assert d["physical_cores"] == 4 and d["max_mhz"] == 4700.0 and d["virtualization"] == "VT-x"
    assert {"avx2", "avx512f"} <= set(d["features"])


def test_meminfo_total_is_below_installed():
    d = P.parse_meminfo(fx("meminfo.txt"))
    assert d["total_gib"] == 15.5 and d["swap_total_gib"] == 2.0


def test_dmidecode_and_upgrade_analysis_matches_the_brief_example():
    info = P.parse_dmidecode_memory(fx("dmidecode_memory.txt"))
    assert len(info["slots"]) == 2 and [s["installed"] for s in info["slots"]] == [True, False]
    assert info["slots"][0]["size_gib"] == 16 and info["slots"][0]["type"] == "DDR4" and info["slots"][0]["configured_speed_mts"] == 3200
    u = P.analyze_upgrade(info)
    assert (u["installed_gib"], u["used_slots"], u["total_slots"], u["max_supported_gib"]) == (16, 1, 2, 64)
    assert u["can_expand"] and u["headroom_gib"] == 48 and u["largest_single_module_gib"] == 32


def test_upgrade_soldered_memory():
    u = P.analyze_upgrade(P.parse_dmidecode_memory(fx("dmidecode_soldered.txt")))
    assert u["soldered_suspected"] and not u["can_expand"] and "soldered" in u["reason"]


def test_upgrade_all_slots_full():
    u = P.analyze_upgrade(P.parse_dmidecode_memory(fx("dmidecode_full.txt")))
    assert not u["can_expand"] and u["free_slots"] == 0 and u["headroom_gib"] == 0


def test_size_units():
    assert P.to_gib("8192 MB") == 8 and P.to_gib("2 TB") == 2048 and P.to_gib("No Module Installed") is None and P.to_gib("Unknown") is None


def test_lsblk_classification_and_filtering():
    d = P.parse_lsblk(fx("lsblk.json"))["disks"]
    assert [x["name"] for x in d] == ["nvme0n1", "sda"]                 # loop device dropped
    assert d[0]["kind"] == "NVMe SSD" and d[0]["interface"] == "NVMe" and d[0]["model"] == "SAMSUNG MZVLQ512HBLU-00B00"
    assert d[1]["kind"] == "HDD" and d[1]["interface"] == "SATA" and d[0]["size_gb"] == 512.1 and len(d[0]["partitions"]) == 2


def test_lspci():
    devs = P.parse_lspci(fx("lspci.txt"))
    g = P.gpus_from_lspci(devs)
    assert [x["vendor"] for x in g] == ["Intel Corporation", "NVIDIA Corporation"] and "Iris Xe" in g[0]["device"]
    assert len(P.network_from_lspci(devs)) == 2


def test_nvidia_smi_and_os_release():
    assert P.parse_nvidia_smi(fx("nvidia_smi.txt")) == [{"name": "NVIDIA GeForce MX450", "vram_mib": 2048, "driver": "535.154.05"}]
    assert P.parse_os_release(fx("os-release"))["pretty_name"] == "Ubuntu 24.04.1 LTS"


def test_battery_health():
    b = P.battery_from_sysfs({"capacity": "82\n", "status": "Discharging\n", "energy_full": "48000000", "energy_full_design": "52000000", "cycle_count": "312"})
    assert b["percent"] == 82 and b["health_percent"] == 92.3 and b["cycle_count"] == 312


def test_garbage_input_does_not_crash():
    assert P.parse_dmidecode_memory("") == {"arrays": [], "slots": []}
    assert P.parse_lscpu("")["model_name"] is None

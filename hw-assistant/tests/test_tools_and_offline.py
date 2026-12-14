import pytest

from hwa.offline import OfflineAssistant
from hwa.tools import Registry, validate_args


def test_capability_discovery_hides_tools_without_a_data_source(make_ctx):
    reg = Registry(make_ctx(drop=("dmidecode_memory", "lspci")))
    names = {t.name for t in reg.available()}
    assert "get_memory_slots" not in names and "get_gpu_info" not in names and "get_cpu_info" in names
    r = reg.call("get_memory_slots")
    assert r["status"] == "error" and "unknown or unavailable" in r["notes"][0]


def test_unknown_tool_and_bad_args_are_rejected_not_executed(reg, ctx):
    assert reg.call("run_command", {"cmd": "rm -rf /"})["status"] == "error"
    assert reg.call("get_cpu_info", {"flags": "--all"})["status"] == "error"
    r = reg.call("get_storage_devices", {"device": "sda; rm -rf /"})
    assert r["status"] == "error" and "lsblk" not in ctx.calls
    assert reg.call("get_storage_devices", {"device": 5})["status"] == "error"
    assert validate_args(reg.tools["get_memory_slots"], {"include_empty_slots": "yes"})


def test_storage_filter_by_device(reg):
    r = reg.call("get_storage_devices", {"device": "sda"})
    assert [d["name"] for d in r["data"]["disks"]] == ["sda"]
    assert reg.call("get_storage_devices", {"device": "sdz"})["status"] == "unavailable"


def test_session_cache_and_ttl(make_ctx):
    t = [0.0]
    ctx = make_ctx()
    reg = Registry(ctx, clock=lambda: t[0])
    reg.call("get_cpu_info"); reg.call("get_cpu_info")
    assert ctx.calls.count("lscpu") == 1                      # static hardware: cached for the session
    reg.call("get_network_adapters"); reg.call("get_network_adapters")
    n = ctx.calls.count("lspci")
    t[0] = 100
    reg.call("get_network_adapters")
    assert ctx.calls.count("lspci") == n + 1                  # dynamic tool: TTL expired -> refetched


def test_memory_slots_permission_fallback_is_honest(make_ctx):
    r = Registry(make_ctx(dmidecode=None)).call("get_memory_slots")
    assert r["status"] == "permission_denied" and "install_sudoers" in r["notes"][0]
    assert r["data"] == {"os_visible_total_gib": 15.5}        # only what is truly known


def test_battery_and_system_and_network(reg):
    assert reg.call("get_battery_info")["data"]["batteries"][0]["health_percent"] == 92.3
    assert reg.call("get_system_info")["data"]["product_version"] == "ThinkPad X1 Carbon Gen 9"
    assert "product_serial" not in reg.call("get_system_info")["data"]
    n = reg.call("get_network_adapters")["data"]["interfaces"]
    assert {(i["interface"], i["type"]) for i in n} == {("wlp0s20f3", "wifi"), ("enp3s0", "wired/other")}


def test_no_battery_desktop(make_ctx):
    assert Registry(make_ctx(battery=False)).call("get_battery_info")["status"] == "unavailable"


# ------------------------------- offline assistant (the brief's examples)
def test_brief_example_ram_upgrade(reg):
    a = OfflineAssistant(reg).ask("Can I add more RAM, and how much?")
    assert "You have 16 GB in 1 of 2 slots." in a and "up to 64 GB" in a and "up to 32 GB" in a


def test_how_much_ram(reg):
    assert OfflineAssistant(reg).ask("How much RAM do I have?").startswith("You have 16 GB of RAM (1 × 16 GB DDR4 @ 3200 MT/s) in 1 of 2 slots.")


def test_is_my_ssd_nvme(reg):
    a = OfflineAssistant(reg).ask("Is my SSD NVMe?")
    assert a.startswith("Yes - nvme0n1 is an NVMe SSD (SAMSUNG MZVLQ512HBLU-00B00)") and "sda: 1 TB HDD" in a


def test_follow_ups(reg):
    bot = OfflineAssistant(reg)
    bot.ask("How much RAM do I have?")
    assert "GeForce MX450" in bot.ask("and what about the GPU?") and "2 GB VRAM" in bot.ask("and the graphics card?")
    bot.ask("how much ram?")
    assert "3200 MT/s" in bot.ask("how fast is it?")           # pronoun follow-up resolves to RAM


def test_offline_says_unknown_instead_of_guessing(make_ctx):
    bot = OfflineAssistant(Registry(make_ctx(dmidecode=None)))
    a = bot.ask("Can I upgrade my RAM?")
    assert "can't tell whether you can upgrade" in a and "install_sudoers" in a and "64" not in a
    assert "can't" in OfflineAssistant(Registry(make_ctx(drop=("lspci",)))).ask("what gpu do I have")
    assert "I can answer questions" in bot.ask("what's the weather like")


def test_soldered_and_full_upgrade_answers(make_ctx):
    assert "soldered" in OfflineAssistant(Registry(make_ctx(dmidecode="dmidecode_soldered.txt"))).ask("can I add more ram")
    a = OfflineAssistant(Registry(make_ctx(dmidecode="dmidecode_full.txt"))).ask("can I add more ram")
    assert "every slot is already populated" in a


def test_summary_and_misc(reg):
    s = OfflineAssistant(reg).ask("give me a summary of my specs")
    for k in ("CPU", "RAM", "STORAGE", "GPU", "OS"):
        assert k in s
    bot = OfflineAssistant(reg)
    assert "Ubuntu 24.04.1 LTS, kernel 6.8.0-45-generic" in bot.ask("what distro am I on")
    assert "82% (discharging)" in bot.ask("battery?") and "4 cores / 8 threads, up to 4.7 GHz" in bot.ask("what cpu")

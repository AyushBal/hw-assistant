"""Command-line chat:  python -m hwa  |  hwa --ask "how much RAM do I have?"  |  hwa --doctor"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import subprocess
import sys

from .agent import Assistant
from .offline import OfflineAssistant
from .system import COMMANDS, SAFE_ENV, SystemContext, build_argv, resolve_binary, sudoers_rule
from .tools import Registry

try:
    import readline  # noqa: F401  (line editing / history in the REPL)
except ImportError:
    pass

BANNER = "Hardware assistant [{mode}] - read-only, allow-listed tools. Type a question, or :help"


def make_assistant(args, registry):
    mode = args.llm
    if mode == "auto":
        from .llm import OllamaLLM
        mode = "ollama" if OllamaLLM.reachable() else "offline"
    if mode == "ollama":
        from .llm import OllamaLLM
        return Assistant(registry, OllamaLLM(args.model)), f"local LLM: ollama:{args.model or os.environ.get('HWA_OLLAMA_MODEL', 'qwen2.5:7b-instruct')}"
    if mode == "anthropic":
        if not args.allow_cloud:
            sys.exit("Refusing to use a cloud model: it would send your hardware details off this machine. Re-run with --allow-cloud to opt in.")
        from .llm import AnthropicLLM
        return Assistant(registry, AnthropicLLM(args.model)), "cloud LLM: anthropic (hardware facts leave this machine)"
    return OfflineAssistant(registry), "offline rules - no LLM"


def doctor(ctx: SystemContext) -> int:
    print("Command availability")
    for key, spec in COMMANDS.items():
        path = resolve_binary(spec.binary)
        line = f"  {key:18s} {path or 'MISSING'}"
        if path and spec.needs_root:
            if os.geteuid() == 0:
                line += "  (running as root - not recommended)"
            else:
                argv = build_argv(key)
                ok = False
                if argv:
                    sudo, _, *rest = argv
                    ok = subprocess.run([sudo, "-n", "-l", *rest], capture_output=True, env=SAFE_ENV, stdin=subprocess.DEVNULL).returncode == 0
                line += "  privilege: " + ("OK (sudoers rule found)" if ok else "NOT AUTHORISED -> run scripts/install_sudoers.sh for slot/max-RAM data")
        print(line)
    print("\nTools exposed to the model")
    reg = Registry(ctx)
    avail = {t.name for t in reg.available()}
    for name in reg.tools:
        print(f"  {'yes' if name in avail else 'NO ':3s}  {name}")
    return 0


def repl(bot, reg, mode):
    print(BANNER.format(mode=mode))
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in (":q", ":quit", ":exit"):
            return 0
        if q == ":help":
            print(":tools  list tools   :raw  show raw tool results   :reset  forget conversation   :quit")
        elif q == ":tools":
            print("\n".join(f"  {t.name}: {t.description}" for t in reg.available()))
        elif q == ":raw":
            print(json.dumps(reg.last_results, indent=2, default=str))
        elif q == ":reset":
            reg.cache.clear()
            getattr(bot, "reset", lambda: setattr(bot, "last", None))()
            print("ok")
        else:
            try:
                print("\nassistant>", bot.ask(q))
                if getattr(bot, "trace", None):
                    print("  [tools: " + "; ".join(bot.trace) + "]")
            except Exception as e:
                print(f"error: {type(e).__name__}: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hwa", description=__doc__)
    ap.add_argument("--ask", help="answer one question and exit")
    ap.add_argument("--llm", choices=["auto", "offline", "ollama", "anthropic"], default="auto")
    ap.add_argument("--model", help="model name for the chosen provider")
    ap.add_argument("--allow-cloud", action="store_true", help="permit sending hardware facts to a cloud LLM")
    ap.add_argument("--doctor", action="store_true", help="check tools, binaries and privilege setup")
    ap.add_argument("--tool", help="run one tool and print its JSON (debugging)")
    ap.add_argument("--print-sudoers", metavar="USER", help="print the sudoers rule for USER (used by install_sudoers.sh)")
    args = ap.parse_args(argv)

    if args.print_sudoers:
        print(sudoers_rule(args.print_sudoers), end="")
        return 0
    ctx = SystemContext()
    if args.doctor:
        return doctor(ctx)
    reg = Registry(ctx)
    if args.tool:
        print(json.dumps(reg.call(args.tool), indent=2))
        return 0
    bot, mode = make_assistant(args, reg)
    if args.ask:
        print(bot.ask(args.ask))
        return 0
    return repl(bot, reg, mode)

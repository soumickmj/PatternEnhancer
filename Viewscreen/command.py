"""`patternenhancer gui`. Apart from the page itself, because gradio is optional and slow to import."""
import secrets
from pathlib import Path

from patternenhancer.Bridge.cli import command


@command("gui", "browser interface (localhost only; research use only)")
def gui(args):
    try:
        from .gui import build_app
    except ModuleNotFoundError as error:
        raise SystemExit(f"{error}: the GUI needs the extra `gui` (pip install patternenhancer[gui])") from None
    roots = [Path(r).resolve() for r in args.root or ["."]]
    if missing := [r for r in roots if not r.is_dir()]:
        raise SystemExit(f"--root {missing[0]} is not a folder")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: {args.host} is not local; the login travels unencrypted: use an SSH tunnel on a shared network")
    # this computer is shared (a cluster node): without a login every other user could read the roots and start jobs
    password = secrets.token_urlsafe(16)
    print(f"login: user patternenhancer, password {password}\nWhoever has it acts with your rights: the roots limit what the GUI "
          "itself reads and writes, not the jobs it starts (extra options and YAML files can point anywhere you can write).", flush=True)
    build_app(roots).queue().launch(server_name=args.host, server_port=args.port, share=False, show_error=True, mcp_server=False,
                                    auth=("patternenhancer", password), allowed_paths=[str(r) for r in roots])


def _arguments(p):
    p.add_argument("--port", type=int, default=7860, help="port of the page")
    p.add_argument("--host", default="127.0.0.1", help="default: this computer only; reach it from elsewhere with an SSH tunnel")
    p.add_argument("--root", action="append", metavar="DIR", help="folder the GUI may read and write (repeatable; default: here)")


gui.arguments = _arguments

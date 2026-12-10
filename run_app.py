"""Entry point:  python run_app.py [--fake] [--port COM5] [--ws ws://192.168.4.1:81]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adas3d.app import App, build_parser  # noqa: E402


def main():
    args = build_parser().parse_args()
    if args.selftest:
        args.fake = True
        from tools.selftest import run_selftest
        run_selftest(args)
        return
    App(args).run()


if __name__ == "__main__":
    main()

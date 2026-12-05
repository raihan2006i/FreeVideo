"""``freevideo generate`` in LTX-2.3 mode (cli.py hands it the arguments after 'generate').

Phase 1 of the port: the engine is not there yet, so it says so plainly and generates nothing. It never falls back
to MiniMax H3.
"""
import sys

from .ltx_bridge import ENGINE_NOT_READY


def main(arguments=None):
    print(ENGINE_NOT_READY, file=sys.stderr)
    return 2

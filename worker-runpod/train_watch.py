"""Entrée du processus isolé. Le diagnostic n’expose ni arguments ni variables locales."""
import os
from pathlib import Path
import runpy
import sys
import threading
import time


def watch(thread):
    while True:
        time.sleep(20)
        frame = sys._current_frames().get(thread)
        stack = []
        while frame and len(stack) < 5:
            stack.append(f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:{frame.f_code.co_name}")
            frame = frame.f_back
        print("JOSIANNE_STACK=" + " > ".join(stack), flush=True)


if __name__ == "__main__":
    sys.path[0] = os.getcwd()
    threading.Thread(target=watch, args=(threading.get_ident(),), daemon=True).start()
    runpy.run_path("run.py", run_name="__main__")

"""
arm_radio_off.py  -  switches off the RoArm-M3-S's Wi-Fi hotspot, which transmits all the time
                     the arm is powered. collect.py talks to the arm over USB, so it doesn't need it.

Arm switched on, its USB cable plugged in, no other script using the arm. From the jelly folder:
    python arm_radio_off.py --arm auto           (or give the arm's port instead of auto)
Then check your phone's Wi-Fi list: the RoArm hotspot should vanish within a minute. If it's still
there, switch the arm off and on again (hold the forearm first). From then on it starts with Wi-Fi off.
The Waveshare web app stops working while the hotspot is off. To bring it back:
    python arm_radio_off.py --arm auto --undo

Commands sent (Waveshare RoArm JSON command set):
    {"T":401,"cmd":0}   Wi-Fi off at start-up, kept after power-off   (--undo sends cmd 1: hotspot on)
    {"T":408}           Wi-Fi off now
    {"T":405}           report the Wi-Fi settings, so you can check
"""
import argparse
import json
import time

import serial
from serial.tools import list_ports

OFF = [{"T": 401, "cmd": 0}, {"T": 408}, {"T": 405}]
UNDO = [{"T": 401, "cmd": 1}, {"T": 405}]


def open_port(name):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = name, 115200, 0.1
    s.rts = False                     # raising RTS or DTR restarts the arm's controller
    s.dtr = False
    s.open()
    time.sleep(0.3)
    return s


def talk(s, cmd, wait=0.6):
    s.reset_input_buffer()
    s.write((json.dumps(cmd) + "\n").encode())
    time.sleep(wait)
    return s.read(4000).decode(errors="ignore")


def find_arm(port):
    names = [p.device for p in list_ports.comports()] if port == "auto" else [port]
    for name in names:
        try:
            s = open_port(name)
        except Exception:
            continue
        try:
            if '"T":1051' in talk(s, {"T": 105}, wait=1.0):
                return s
        except Exception:
            pass
        s.close()
    raise SystemExit("No RoArm-M3 answered on " + (", ".join(names) or "any port")
                     + ". Check the 12 V switch and the arm's USB cable, and stop any other script using the arm.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="auto", help="the arm's serial port, or auto to search for it")
    ap.add_argument("--undo", action="store_true", help="turn the hotspot back on at start-up")
    a = ap.parse_args()
    s = find_arm(a.arm)
    print("found the arm on", s.port)
    for cmd in (UNDO if a.undo else OFF):
        reply = talk(s, cmd)
        print("sent", json.dumps(cmd))
        for line in reply.splitlines():
            line = line.strip()
            if line and '"T":1051' not in line:            # skip routine position reports
                print("   arm replied:", line[:300])
    s.close()
    if a.undo:
        print("Done. Switch the arm off and on again: the hotspot comes back.")
    else:
        print("Done. Check your phone's Wi-Fi list: the RoArm hotspot should vanish within a minute.")
        print("If it's still there, switch the arm off and on again. It now starts up with Wi-Fi off.")


if __name__ == "__main__":
    main()

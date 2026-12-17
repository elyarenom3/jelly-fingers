"""
arm_radio_off.py  -  switches off the RoArm-M3-S's Wi-Fi hotspot, which transmits all the time
                     the arm is powered. collect.py talks to the arm over USB, so it doesn't need it.

Arm switched on, its USB cable plugged in, no other script using the arm. From the jelly folder:
    python arm_radio_off.py --arm auto           (or give the arm's port instead of auto)
Then I check my phone's Wi-Fi list: the RoArm hotspot should vanish within a minute. If it's still
there, switch the arm off and on again (hold the forearm first). From then on it starts with Wi-Fi off.
The Waveshare web app stops working while the hotspot is off. To bring it back:
    python arm_radio_off.py --arm auto --undo

Commands sent (Waveshare RoArm JSON command set):
    {"T":407,"mode":0,...}   writes wifiConfig.json: Wi-Fi off at start-up, kept after power-off,
                             hotspot name and password spelt out   (--undo sends mode 1: hotspot on)
    {"T":408}                Wi-Fi off now (407 also starts the hotspot straight away)
    {"T":405}                report the Wi-Fi settings, so I can check
I don't use {"T":401}, which only sets the start-up mode: when the arm started with Wi-Fi off, it rewrote
wifiConfig.json with leftover memory as the hotspot name (17 Dec: "i_mo?O"). The names that 405 reports
are just as unreliable, so I print only its start-up mode and IP.
"""
import argparse
import json
import time

import serial
from serial.tools import list_ports

NAMES = {"ap_ssid": "RoArm-M3", "ap_password": "12345678", "sta_ssid": "none", "sta_password": "none"}
OFF = [{"T": 407, "mode": 0, **NAMES}, {"T": 408}, {"T": 405}]
UNDO = [{"T": 407, "mode": 1, **NAMES}, {"T": 405}]
MODES = {0: "off", 1: "hotspot", 2: "joins a network", 3: "hotspot and joins a network"}


def open_port(name):
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = name, 115200, 0.1
    s.open()
    # RTS on by itself restarts the arm's controller. The port opens with both lines on, and setting both off
    # before open() let pyserial drop DTR first, which restarted the arm every time. So RTS goes off first.
    s.rts = False
    s.dtr = False
    time.sleep(0.3)
    return s


def talk(s, cmd, wait=0.6):
    s.reset_input_buffer()
    s.write((json.dumps(cmd) + "\n").encode())
    time.sleep(wait)
    return s.read(4000).decode(errors="ignore")


def find_arm(port):
    if port == "auto":                    # USB ports only: Bluetooth and debug ports would each cost the full wait
        names = [p.device for p in list_ports.comports() if p.vid is not None]
    else:
        names = [port]
    for name in names:
        try:
            s = open_port(name)
        except Exception:
            continue
        # If the arm does restart (just powered on, or another script restarted it), it only answers about
        # 6 s later, after its start-up, so I keep asking for up to 10 s.
        try:
            end = time.time() + 10
            while time.time() < end:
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
            if line.startswith('{"wifi_mode_on_boot"'):    # 405's report: its names can be leftover memory
                try:
                    info = json.JSONDecoder(strict=False).raw_decode(line)[0]     # other text can follow it
                    line = f'Wi-Fi at start-up: {MODES.get(info["wifi_mode_on_boot"], "?")}, IP now: {info["ip"]}'
                except (ValueError, KeyError):
                    pass
            if line and '"T":1051' not in line:            # skip routine position reports
                print("   arm replied:", line[:300])
    s.close()
    if a.undo:
        print("Done. The RoArm-M3 hotspot is on again, and the arm starts up with it.")
    else:
        print("Done. Check the phone's Wi-Fi list: the RoArm hotspot should vanish within a minute.")
        print("If it's still there, switch the arm off and on again. It now starts up with Wi-Fi off.")


if __name__ == "__main__":
    main()

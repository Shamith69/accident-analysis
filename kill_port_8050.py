"""
kill_port_8050.py — Cross-platform port killer
Finds and kills any process listening on port 8050, then exits.
Run: python kill_port_8050.py
"""

import subprocess
import sys
import os
import socket
import re

PORT = 8050

def is_port_free(port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            result = s.connect_ex(("127.0.0.1", port))
            return result != 0  # 0 means connected = port is in use
    except Exception:
        return True

def kill_port_windows(port):
    """Use netstat + taskkill on Windows."""
    killed = []
    try:
        result = subprocess.run(
            ["netstat", "-ano"],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stdout.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                parts = line.split()
                pid = parts[-1]
                if pid.isdigit():
                    subprocess.run(
                        ["taskkill", "/PID", pid, "/F"],
                        capture_output=True
                    )
                    killed.append(pid)
                    print(f"  Killed PID {pid} (was listening on port {port})")
    except FileNotFoundError:
        pass
    return killed

def kill_port_unix(port):
    """Use lsof on Unix/Mac."""
    killed = []
    try:
        result = subprocess.run(
            ["lsof", "-t", f"-i:{port}"],
            capture_output=True, text=True, timeout=10
        )
        for pid in result.stdout.strip().splitlines():
            if pid.isdigit():
                subprocess.run(["kill", "-9", pid])
                killed.append(pid)
                print(f"  Killed PID {pid} (was listening on port {port})")
    except FileNotFoundError:
        pass
    return killed

if __name__ == "__main__":
    print(f"Checking port {PORT}...")
    if is_port_free(PORT):
        print(f"  Port {PORT} is already free.")
        sys.exit(0)

    print(f"  Port {PORT} is in use. Attempting to kill...")
    if sys.platform == "win32":
        killed = kill_port_windows(PORT)
    else:
        killed = kill_port_unix(PORT)

    if killed:
        import time
        time.sleep(1)
        if is_port_free(PORT):
            print(f"  Port {PORT} is now free. {len(killed)} process(es) terminated.")
        else:
            print(f"  Warning: Port {PORT} may still be in use.")
    else:
        print(f"  Could not find process on port {PORT} via standard methods.")
        print(f"  Try: Task Manager -> End Task on python.exe processes.")

    sys.exit(0)

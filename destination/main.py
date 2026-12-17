"""Destination game host main loop."""

from __future__ import annotations

import argparse
import time

from destination.game_controller.keyboard_backend import MockKeyBackend, WindowsSendInputBackend
from destination.game_controller.mapper import GameControlMapper
from destination.receiver.control_receiver import ControlUdpReceiver
from shared.config import DEFAULT_DEST_HOST, DEFAULT_DEST_PORT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default=DEFAULT_DEST_HOST)
    parser.add_argument("--listen-port", type=int, default=DEFAULT_DEST_PORT)
    parser.add_argument("--rate-hz", type=float, default=100.0)
    parser.add_argument("--dry-run", action="store_true", help="Use MockKeyBackend instead of OS SendInput")
    parser.add_argument("--arrows", action="store_true", help="Use Arrow keys instead of WASD")
    args = parser.parse_args()

    bindings = None
    if args.arrows:
        bindings = {
            "steer_left": "LEFT",
            "steer_right": "RIGHT",
            "accelerate": "UP",
            "brake": "DOWN",
            "nitro": "SPACE",
            "drift": "DOWN",
        }

    backend = MockKeyBackend() if args.dry_run else WindowsSendInputBackend()
    mapper = GameControlMapper(backend, bindings=bindings)
    receiver = ControlUdpReceiver(args.listen_host, args.listen_port)
    receiver.start()
    print(f"Destination listening on {args.listen_host}:{receiver.bound_port} (dry_run={args.dry_run})", flush=True)

    period = 1.0 / args.rate_hz
    last_print = 0.0
    try:
        while True:
            now = time.monotonic()
            state, is_stale = receiver.current_state()
            held = mapper.apply(state, is_stale=is_stale, now=now)
            if (now - last_print) >= 0.25:
                reason = "stale" if is_stale else (state.reason if state else "none")
                print(f"held={sorted(held)} reason={reason}", flush=True)
                last_print = now
            elapsed = time.monotonic() - now
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("Stopping Destination and releasing all keys...")
    finally:
        mapper.release_all()
        receiver.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

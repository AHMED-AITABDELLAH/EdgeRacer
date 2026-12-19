"""Tests for the convenience launcher run_edgeracer.py."""

from __future__ import annotations

import argparse
import subprocess
import sys
import unittest
from pathlib import Path

import run_edgeracer
from shared.config import PROJECT_ROOT


class TestLauncher(unittest.TestCase):
    def test_build_commands_live_and_replay(self) -> None:
        live_args = argparse.Namespace(
            mqtt_host=None,
            mqtt_port=1883,
            arrows=True,
            dry_run=True,
            no_dashboard=False,
            no_mosquitto=False,
            replay=None,
            speed=1.0,
            vision_source="synthetic",
            vision_replay=None,
            require_vision=True,
            camera_index=0,
            camera_preview=False,
        )
        cmds = dict(run_edgeracer.build_commands(live_args, "192.168.1.10"))
        self.assertIn("--arrows", cmds["dest"])
        self.assertIn("--dry-run", cmds["dest"])
        self.assertIn("edge_node.main", cmds["edge"])
        self.assertIn("--require-vision", cmds["edge"])
        self.assertIn("edge_node.monitoring.dashboard", cmds["dash"])
        self.assertIn("192.168.1.10", cmds["iot"])
        self.assertIn("camera_device.camera_client.sender", cmds["cam"])
        self.assertIn("synthetic", cmds["cam"])

        replay_args = argparse.Namespace(
            mqtt_host=None,
            mqtt_port=1883,
            arrows=False,
            dry_run=True,
            no_dashboard=True,
            no_mosquitto=True,
            replay=Path("clip.csv"),
            speed=2.0,
            vision_source="none",
            vision_replay=None,
            require_vision=False,
            camera_index=0,
            camera_preview=False,
        )
        rcmds = dict(run_edgeracer.build_commands(replay_args, "192.168.1.10"))
        self.assertNotIn("dash", rcmds)
        self.assertNotIn("cam", rcmds)
        self.assertIn("--replay", rcmds["iot"])

        phone_args = argparse.Namespace(
            mqtt_host=None,
            mqtt_port=1883,
            arrows=False,
            dry_run=True,
            no_dashboard=False,
            no_mosquitto=True,
            replay=None,
            speed=1.0,
            loop=True,
            vision_source="phone-web",
            vision_replay=None,
            require_vision=True,
            camera_index=0,
            camera_preview=False,
            camera_http_port=8443,
            camera_ws_port=8765,
        )
        pcmds = dict(run_edgeracer.build_commands(phone_args, "192.168.1.10"))
        self.assertIn("--pairing-url", pcmds["dash"])
        self.assertIn("--lan-ip", pcmds["cam"])
        self.assertIn("192.168.1.10", pcmds["cam"])

        loop_args = argparse.Namespace(
            mqtt_host=None,
            mqtt_port=1883,
            arrows=False,
            dry_run=True,
            no_dashboard=False,
            no_mosquitto=True,
            replay=Path("clip.csv"),
            speed=1.0,
            loop=True,
            vision_source="synthetic",
            vision_replay=None,
            require_vision=True,
            camera_index=0,
            camera_preview=False,
            camera_http_port=8443,
            camera_ws_port=8765,
        )
        lcmds = dict(run_edgeracer.build_commands(loop_args, "192.168.1.10"))
        self.assertIn("--loop", lcmds["iot"])
        self.assertIn("--loop", lcmds["cam"])

    def test_launcher_replay_dry_run_smoke(self) -> None:
        clip = next((PROJECT_ROOT / "ml" / "datasets" / "raw" / "real").glob("neutral_*.csv"))
        res = subprocess.run(
            [
                sys.executable,
                "run_edgeracer.py",
                "--replay",
                str(clip),
                "--speed",
                "4.0",
                "--dry-run",
                "--no-dashboard",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("[dest] Destination listening on", res.stdout)
        self.assertIn("[edge] EdgeNode listening on", res.stdout)
        self.assertIn("[iot] Replayed", res.stdout)
        self.assertIn("All processes stopped.", res.stdout)


if __name__ == "__main__":
    unittest.main()

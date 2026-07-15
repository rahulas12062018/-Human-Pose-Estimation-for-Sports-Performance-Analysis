"""
demo.py

The simplest possible entry point: point it at any sports video and get a
full performance analysis. This is a thin wrapper around
analyze_performance.py intended for quick demos / viva presentations.

Usage:
    python demo.py path/to/video.mp4
"""

import sys
import subprocess
import os

def main():
    if len(sys.argv) < 2:
        print("Usage: python demo.py <path_to_video.mp4>")
        sys.exit(1)

    video_path = sys.argv[1]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    analyze_script = os.path.join(script_dir, "analyze_performance.py")

    subprocess.run([sys.executable, analyze_script, "--video", video_path])


if __name__ == "__main__":
    main()

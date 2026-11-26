from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = PROJECT_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "Scripts" / "python.exe"
REQUIREMENTS = Path(__file__).with_name("requirements.txt")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the MIND-small news demo.")
    parser.add_argument("--out-dir", help="Directory containing the notebook run outputs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8019)
    args = parser.parse_args()

    environment = os.environ.copy()
    if args.out_dir:
        output_dir = Path(args.out_dir)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir
        environment["MIND_OUT"] = str(output_dir.resolve())

    if not VENV_PYTHON.is_file():
        subprocess.run(
            [sys.executable, "-m", "venv", str(VENV_DIR)],
            cwd=PROJECT_ROOT,
            check=True,
        )

    dependencies = subprocess.run(
        [
            str(VENV_PYTHON),
            "-c",
            (
                "import fastapi, uvicorn, dotenv, numpy, pandas, scipy, "
                "sklearn, matplotlib, torch, tqdm, IPython"
            ),
        ],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if dependencies.returncode:
        subprocess.run(
            [str(VENV_PYTHON), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
            cwd=PROJECT_ROOT,
            check=True,
        )

    return subprocess.call(
        [
            str(VENV_PYTHON),
            "-m",
            "uvicorn",
            "server.main:app",
            "--app-dir",
            str(PROJECT_ROOT / "demo"),
            "--host",
            args.host,
            "--port",
            str(args.port),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
    )


if __name__ == "__main__":
    raise SystemExit(main())

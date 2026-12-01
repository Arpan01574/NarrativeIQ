"""Launch the local dashboard from a terminal or an IDE."""
import os
import subprocess
import sys
from pathlib import Path


def in_streamlit_session():
    # Plain Python may have no Streamlit installation. Only a running
    # Streamlit process will already have imported it before executing app.py.
    if "streamlit" not in sys.modules:
        return False
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    return get_script_run_ctx(suppress_warning=True) is not None


def main():
    entry = Path(__file__).resolve().parents[1] / "app.py"
    checkout = (entry.parent / "pyproject.toml").is_file()
    root = entry.parent if checkout else Path.cwd()
    venv_python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = venv_python if checkout and venv_python.is_file() else sys.executable
    options = [] if (root / ".streamlit/config.toml").is_file() else [
        "--server.address=127.0.0.1", "--server.headless=false",
        "--server.showEmailPrompt=false", "--browser.gatherUsageStats=false",
    ]
    args = list(sys.argv[1:])
    if "--local-only" in args:
        args.remove("--local-only")
        if any(arg.startswith("--server.address") for arg in args):
            raise SystemExit("Local mode uses 127.0.0.1. Remove the address override.")
        env = dict(os.environ, NARRATIVEIQ_LOCAL_ONLY="1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   GEMINI_API_KEY="", GOOGLE_API_KEY="")
        return subprocess.call([python, "-B", "-m", "streamlit", "run", str(entry),
                                "--server.address=127.0.0.1", "--browser.gatherUsageStats=false",
                                "--server.enableAgentApi=false", "--server.showEmailPrompt=false",
                                "--client.showErrorDetails=none", *args], cwd=root, env=env)
    return subprocess.call([python, "-B", "-m", "streamlit", "run", str(entry), *options, *args], cwd=root)

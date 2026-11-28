"""Local pilot access. A missing or invalid configured credential file fails closed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import time


EDITOR = re.compile(r"editor(?::[a-z0-9][a-z0-9._-]{0,63})?")
STUDY = re.compile(r"study:[1-9][0-9]*")


def initialize(path, studies=(), editors=()):
    """Each scope has a different random access key. Never overwrite an existing file."""
    if any(i <= 0 for i in studies):
        raise ValueError("Study IDs must be positive.")
    accounts = [f"editor:{name.strip().casefold()}" for name in editors] or ["editor"]
    if len(set(accounts)) != len(accounts) or not all(EDITOR.fullmatch(a) for a in accounts):
        raise ValueError("Use different editor IDs of up to 64 letters, digits, dots, dashes or underscores.")
    keys = {scope: secrets.token_urlsafe(32) for scope in [*accounts, *(f"study:{i}" for i in studies)]}
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        json.dump(keys, out, indent=2)


def credentials(path):
    values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (not isinstance(values, dict) or not any(EDITOR.fullmatch(name) for name in values)
            or any(not (EDITOR.fullmatch(name) or STUDY.fullmatch(name)) for name in values)
            or ("editor" in values and any(name.startswith("editor:") for name in values))
            or any(not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", k) for k in values.values())
            or len(set(values.values())) != len(values)):
        raise ValueError("Invalid access configuration.")
    return {scope: hashlib.sha256(key.encode()).digest() for scope, key in values.items()}


def identity(keys, scope, token):
    digest = hashlib.sha256(token.encode()).digest()
    active = None
    for account, key in keys.items():
        permitted = EDITOR.fullmatch(account) if scope == "editor" else STUDY.fullmatch(scope) and account == scope
        if permitted and secrets.compare_digest(key, digest):
            active = account
    return active


def authorized(keys, scope, token):
    return identity(keys, scope, token) is not None


def editor_id(st):
    auth = st.session_state.get("_pilot_access")
    if auth and auth[0] == "editor" and auth[3].startswith("editor:"):
        return auth[3].split(":", 1)[1]
    return None


def require_access(st):
    path = os.environ.get("NARRATIVEIQ_ACCESS_FILE")
    if path is None and os.getenv("NARRATIVEIQ_REQUIRE_ACCESS") != "1":
        return
    try:
        keys = credentials(path or "")
    except (OSError, ValueError):
        st.error("Access is locked. The operator must provide a valid credentials file.")
        st.stop()
        return

    scope = "study:" + st.query_params["study"] if "study" in st.query_params else "editor"
    auth = st.session_state.get("_pilot_access")
    now = time.monotonic()
    if (auth and len(auth) == 4 and auth[0] == scope and auth[3] in keys
            and secrets.compare_digest(auth[1], keys[auth[3]])
            and now - auth[2] < 1800):
        if name := editor_id(st):
            st.sidebar.caption(f"Signed in as {name}")
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        st.session_state["_pilot_access"] = (scope, keys[auth[3]], now, auth[3])
        return
    if auth:
        st.session_state.clear()
        st.rerun()
    st.title("NarrativeIQ")
    st.caption("Enter the access key for this study." if scope != "editor" else "Private editorial workspace")
    with st.form("pilot_login", clear_on_submit=True):
        token = st.text_input("Access key", type="password")
        if st.form_submit_button("Sign in"):
            account = identity(keys, scope, token)
            if account:
                st.session_state["_pilot_access"] = (scope, keys[account], now, account)
                st.rerun()
            st.error("Access denied.")
    st.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create private pilot credentials outside the project.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--study", type=int, action="append", default=[])
    parser.add_argument("--editor", action="append", default=[], help="Individual editor ID. Repeat for each person.")
    args = parser.parse_args()
    initialize(args.file, args.study, args.editor)
    print("Access file created. Keep it private and distribute only individual keys.")

FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /opt/narrativeiq
COPY pyproject.toml ./
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml','rb'))['project']['dependencies'], sep='\n')" > /tmp/deps.txt \
    && python -m pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
    && python -m pip install --no-cache-dir 'torch==2.15.0+cpu' -r /tmp/deps.txt \
    && python -m pip check
RUN useradd --create-home --uid 10001 editor \
    && install -d -o editor -g editor -m 700 /var/lib/narrativeiq
ENV NARRATIVEIQ_DATA=/var/lib/narrativeiq NARRATIVEIQ_HOME=/opt/narrativeiq HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY app.py README.md LICENSE NOTICE ./
COPY src/__init__.py src/cli.py src/
COPY src/core/ src/core/
COPY src/engine/ src/engine/
COPY src/interface/ src/interface/
COPY src/scripts/ src/scripts/
COPY .streamlit/config.toml .streamlit/config.toml

FROM dependencies AS checks
COPY src/tests/ src/tests/
COPY evaluation/ evaluation/
USER editor
ENV NARRATIVEIQ_TEST_MODEL=0
CMD ["python", "-B", "-m", "unittest", "discover", "-s", "src/tests"]

FROM dependencies AS runtime
USER editor
ENV NARRATIVEIQ_ACCESS_FILE=/run/secrets/narrativeiq-access.json NARRATIVEIQ_REQUIRE_ACCESS=1 NARRATIVEIQ_LOCAL_ONLY=1
EXPOSE 8504
HEALTHCHECK --interval=15s --timeout=4s --start-period=25s --retries=3 CMD ["python", "-B", "-c", "import urllib.request; assert urllib.request.urlopen('http://127.0.0.1:8504/_stcore/health', timeout=3).read() == b'ok'"]
CMD ["python", "-B", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableAgentApi=false", "--server.fileWatcherType=none"]

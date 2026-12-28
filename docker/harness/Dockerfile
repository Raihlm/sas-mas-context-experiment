# Linux image that runs the official SWE-bench evaluation harness.
# Used on Windows, where the harness cannot run natively: it imports the Unix-only `resource` module,
# and it writes eval.sh and patch.diff with Windows line endings, which corrupts them inside the
# Linux test containers. The harness talks to the host's Docker through the mounted socket, so the
# test containers and instance images are the same ones the agent runs used.
FROM python:3.11-slim
RUN pip install --no-cache-dir swebench==4.1.0
WORKDIR /work

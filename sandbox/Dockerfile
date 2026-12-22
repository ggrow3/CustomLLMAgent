# The sandbox image: every shell command the agent runs executes in a
# container made from this image.
#
# Edit this file to add what your projects need (languages, compilers,
# libraries), then rebuild:
#
#   docker build -t agent-sandbox:latest sandbox
#
# The container runs with no network and a read-only root filesystem, so
# anything a command needs must already be in the image or in the workspace.
FROM python:3.12-slim

# The planner and executor are told what is installed here: when you add or
# remove something, update SANDBOX_NOTE in app/policy.py to match.
#
# pytest for the test step. Pillow and matplotlib so a run can save pictures and
# charts to files: the container has no screen, so nothing that opens a window
# (turtle, tkinter, plt.show) can work here.
RUN pip install --no-cache-dir pytest==9.2.0 pillow==13.0.0 matplotlib==3.11.2

ENV HOME=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /workspace

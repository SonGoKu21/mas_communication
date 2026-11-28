ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM ${BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends iptables iproute2 \
    && rm -rf /var/lib/apt/lists/*
COPY src/mas_faults/tac /opt/mas_faults/tac
RUN touch /opt/mas_faults/__init__.py
ENV PYTHONPATH=/opt
ENTRYPOINT ["python", "-m", "mas_faults.tac.gateway"]

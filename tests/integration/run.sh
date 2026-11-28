#!/bin/sh
# Integration test: the official LiteLLM image runs the stub upstream, the proxy with the openai_siwc provider and
# the checks, all on 127.0.0.1 inside one container without network. LiteLLM itself is never pip-installed.
#
#   tests/integration/run.sh ghcr.io/berriai/litellm@sha256:<digest>
set -eu
IMAGE=${1:?usage: run.sh <litellm image pinned by digest>}
case "$IMAGE" in
    *@sha256:*) ;;
    *) echo "pin the image by digest (image@sha256:...)" >&2; exit 2 ;;
esac
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec docker run --rm --network none \
    -v "$ROOT/src:/opt/siwc/src:ro" \
    -v "$ROOT/tests/integration:/it:ro" \
    -e PYTHONPATH=/opt/siwc/src \
    -e OPENAI_SIWC_CONFIG=/it/siwc-config.json \
    -e LITELLM_LOCAL_MODEL_COST_MAP=True \
    -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint sh "$IMAGE" /it/inside.sh

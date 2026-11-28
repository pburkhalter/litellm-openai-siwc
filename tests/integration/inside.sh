#!/bin/sh
# Runs inside the LiteLLM image (tests/integration/run.sh): the stub, the proxy with the provider, the checks.
set -eu
# a throwaway master key for this run (LiteLLM refuses to start without one); never printed
LITELLM_MASTER_KEY="sk-$(python -c 'import secrets; print(secrets.token_hex(32))')"
export LITELLM_MASTER_KEY
python /it/stub_upstream.py --port 18080 --write-credentials /tmp/siwc/credentials.json > /tmp/stub.log 2>&1 &
i=0
while [ ! -s /tmp/siwc/credentials.json ] && [ "$i" -lt 100 ]; do sleep 0.1; i=$((i + 1)); done
python -c "import importlib.metadata as m; print(\"litellm\", m.version(\"litellm\"))"
litellm --config /it/litellm-config.yaml --host 127.0.0.1 --port 4000 --num_workers 1 > /tmp/litellm.log 2>&1 &
status=0
python /it/run_checks.py --proxy http://127.0.0.1:4000 --stub http://127.0.0.1:18080 \
    --credentials /tmp/siwc/credentials.json --log /tmp/litellm.log || status=$?
echo "----- provider lines of the LiteLLM log"
grep "openai-siwc" /tmp/litellm.log || true
if [ "$status" -ne 0 ]; then
    echo "----- LiteLLM log (tail)"
    tail -n 80 /tmp/litellm.log
    echo "----- stub log (tail)"
    tail -n 40 /tmp/stub.log
fi
exit "$status"

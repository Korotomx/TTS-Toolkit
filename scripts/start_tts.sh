#!/usr/bin/env bash
set -euo pipefail
: "${TTS_RUNTIME:?Set TTS_RUNTIME to the upstream repository directory}"
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
exec "${PYTHON:-python3}" "$script_dir/tts_server_wrapper.py" "$@"

#!/usr/bin/env bash
# vLLM launcher that does not depend on the venv's console-script shebang (the venv was created under another path).
D="$(cd "$(dirname "$0")" && pwd)"
exec "$D/.venv-vllm/bin/python" -c 'import sys; from vllm.entrypoints.cli.main import main; sys.argv[0] = "vllm"; sys.exit(main())' "$@"

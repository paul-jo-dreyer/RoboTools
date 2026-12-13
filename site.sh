#!/usr/bin/env bash
# Build and serve the documentation site (ProperDocs).
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
cd "$ROOT"

usage() {
  cat <<USAGE
usage: ./site.sh <command>

  build            strict build into site/
  serve [--port N] dev server on 127.0.0.1:\${PORT:-8000}
USAGE
}

need_docs() {
  if ! uv run --group docs python -c 'import properdocs' >/dev/null 2>&1; then
    echo "run: uv sync --group docs" >&2
    exit 1
  fi
}

cmd="${1:-}"
[ $# -gt 0 ] && shift

case "$cmd" in
  build)
    need_docs
    uv run --group docs properdocs build --strict "$@"
    ;;
  serve)
    port="${PORT:-8000}"
    if [ "${1:-}" = "--port" ]; then
      port="${2:?--port needs a value}"
      shift 2
    fi
    need_docs
    uv run --group docs properdocs serve --dev-addr "127.0.0.1:${port}" "$@"
    ;;
  # Task 2 adds `keep` and `new` here, each running:
  #   uv run python -m sitekit <cmd> "$@"
  "" | -h | --help)
    usage
    [ -n "$cmd" ] || exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

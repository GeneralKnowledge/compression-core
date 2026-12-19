#!/usr/bin/env bash
# Release check: build wheel + sdist, install each into a clean venv with no optional
# dependencies, import, and run examples/smoke.py from outside the checkout. With
# REF=<tag|branch|sha>, also install from the Git repository at that ref.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PYTHON:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
$PY -m venv "$work/build" && "$work/build/bin/pip" -q install build
"$work/build/bin/python" -m build -q --wheel --sdist --outdir "$work/dist" "$here" >/dev/null
ls "$work/dist"
check() {   # $1 = label, rest = pip install args
  local label=$1; shift
  rm -rf "$work/venv"; $PY -m venv "$work/venv"
  "$work/venv/bin/pip" -q install "$@"
  (cd "$work" && "$work/venv/bin/python" "$here/examples/smoke.py")
  "$work/venv/bin/python" - <<'PY'
import importlib.metadata as m, sys
name = [d.metadata["Name"] for d in m.distributions() if d.metadata["Name"] in ("compression-core", "compression-core")][0]
extra = sorted({d.metadata["Name"].lower() for d in m.distributions()} - {"pip", "setuptools", name})
print(name, "installed with:", extra or "nothing else")
assert "torch" not in extra
PY
  echo "PASS $label"
}
check wheel "$work"/dist/*.whl
check sdist "$work"/dist/*.tar.gz
if [ -n "${REF:-}" ]; then
  url=$(git -C "$here" remote get-url origin | sed 's#\.git$##')
  check "git@$REF" "git+$url@$REF"
fi

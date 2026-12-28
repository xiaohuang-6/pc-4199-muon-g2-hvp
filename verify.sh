#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 1. Refuse python3 -O and PYTHONOPTIMIZE=1 on every Python verification script
for s in src/arb_certify.py src/audit_primary_sources.py src/build_manifest.py src/tamper_suite.py; do
  if python3 -B -O "$s" --verify >/dev/null 2>&1; then
    echo "FAIL: python3 -O was not refused by $s" >&2
    exit 1
  fi
  if PYTHONOPTIMIZE=1 python3 -B "$s" --verify >/dev/null 2>&1; then
    echo "FAIL: PYTHONOPTIMIZE=1 was not refused by $s" >&2
    exit 1
  fi
done
echo "PY_O_REFUSED=True"
echo "PYTHONOPTIMIZE_1_REFUSED=True"

# 2. Bytecode count before
PYC_BEFORE=$(find . -not -path './.git/*' \( -name '*.pyc' -o -name '__pycache__' \) | wc -l)
echo "PYC_BEFORE=$PYC_BEFORE"

# 3. Compile & run ISO C++17 independent cross-check engine with strict warnings-as-errors
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror src/cpp17_crosscheck.cpp -o "$TMPD/cpp17_crosscheck"
echo "CPP17_WARNINGS=0"
"$TMPD/cpp17_crosscheck" "$TMPD/cpp17_crosscheck.json"
diff -u data/cpp17_crosscheck.json "$TMPD/cpp17_crosscheck.json"
echo "CPP17_MATCH=BYTE_IDENTICAL"

# 4. Verify 80-dps Arb + SymPy certifications
python3 -u -B src/arb_certify.py --verify

# 5. Verify C++17 vs Arb cross-check + primary-source audit
python3 -u -B src/audit_primary_sources.py --verify

# 6. Verify SHA-256 manifest
python3 -u -B src/build_manifest.py --verify

# 7. Run 28 tamper tests + leak scan + forbidden-file check + Markdown math balance
python3 -u -B src/tamper_suite.py

# 8. Bytecode count after
PYC_COUNT=$(find . -not -path './.git/*' \( -name '*.pyc' -o -name '__pycache__' \) | wc -l)
echo "PYC_COUNT=$PYC_COUNT"
test "$PYC_COUNT" -eq 0
echo "ALL_GATES=PASS"

#!/usr/bin/env bash
# run-checks.sh — repository verification gates. Every check prints PASS/FAIL
# with its pass condition. A FAIL exits non-zero (CI blocks the deploy).
#
# Usage: bash tools/run-checks.sh [--dist website/dist]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST="$ROOT/website/dist"
if [ "${1:-}" = "--dist" ]; then DIST="${2:-$DIST}"; fi
PASS=0; FAIL=0
check() { # name condition
  if [ "$2" = "0" ]; then echo "PASS  $1"; PASS=$((PASS+1)); else echo "FAIL  $1"; FAIL=$((FAIL+1)); fi
}
count() { find "$1" -type f 2>/dev/null | wc -l; }
min_bytes() { [ "$(stat -c%s "$1" 2>/dev/null || echo 0)" -ge "$2" ]; }

# 1. Artifact audit — deliverables exist and are non-trivial
ART_OK=1
for f in README.md LICENSE THIRD_PARTY_NOTICES.md \
  books/main-book.docx books/main-book.pdf \
  books/companion-workbook.docx books/companion-workbook.pdf \
  training/slide-deck.pptx training/slide-deck.pdf \
  training/trainer-guide.docx training/trainer-guide.pdf \
  training/student-guide.docx training/student-guide.pdf \
  tutorials/part-00-introduction.md tutorials/part-07-embed-and-deploy.md \
  website/package.json website/package-lock.json \
  app/package.json app/package-lock.json \
  app/public/weights/recall-euler.json app/public/weights/parity-rotary.json; do
  min_bytes "$ROOT/$f" 500 || { echo "      missing/too small: $f"; ART_OK=0; }
done
TUT_N=$(count "$ROOT/tutorials")
[ "$TUT_N" -ge 8 ] || ART_OK=0
check "artifact audit (deliverables present, tutorials=$TUT_N)" "$((1-ART_OK))"

# 2. FOSS license audit — every locked dependency has an allow-listed license
node "$ROOT/tools/checks/license-audit.mjs" "$ROOT/app/package-lock.json" "$ROOT/website/package-lock.json"
check "FOSS license audit (lockfiles vs allowlist)" "$?"

# 3. Simulation smoke tests — run the shipped numeric core + replay toy models
node "$ROOT/app/tests/run-tests.mjs" > /dev/null 2>&1
check "simulation smoke tests (duality, chunks, rope, replay)" "$?"

# 4. localStorage round-trip — tracker export/import with mocked storage
node "$ROOT/tools/checks/localstorage-roundtrip.mjs"
check "localStorage import/export round-trip" "$?"

# 5. Keyboard/ARIA audit — static source scan
node "$ROOT/tools/checks/aria-audit.mjs" "$ROOT/website/src"
check "keyboard/ARIA audit (labels + focus rings)" "$?"

# 6. Bundle budget + offline fallback + embedded-app smoke (needs a build)
if [ -d "$DIST" ]; then
  node "$ROOT/tools/checks/bundle-budget.mjs" "$DIST"
  check "bundle budget (main ≤400KB, game ≤1MB, app ≤300KB gzip)" "$?"
  node "$ROOT/tools/checks/offline-fallback.mjs" "$DIST"
  check "offline fallback (no external fetches in app bundle)" "$?"
  [ -f "$DIST/app/index.html" ] && grep -q 'id="root"' "$DIST/app/index.html" && \
    grep -rq "scanAsConvolution: convolution view" "$DIST/app/assets" 2>/dev/null
  check "embedded app smoke (bundle present + core symbols)" "$?"
else
  echo "SKIP  bundle checks (--dist not provided; run website build first)"
fi

echo "-----"
echo "$PASS passed, $FAIL failed"
[ "$FAIL" = "0" ]

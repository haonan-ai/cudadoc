#!/usr/bin/env bash
set -euo pipefail

# Zero-pip user-local installer for cudadoc (~/.local/bin/cudadoc)
PREFIX="${HOME}/.local"
LIB_DIR="${PREFIX}/share/cudadoc"
BIN_DIR="${PREFIX}/bin"
REPO="${CUDADOC_REPO:-https://github.com/haonan-ai/cudadoc}"
REF="${CUDADOC_REF:-main}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 (>=3.10) is required." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading cudadoc (${REF})..."
curl -fsSL "${REPO}/archive/refs/heads/${REF}.tar.gz" -o "${TMP_DIR}/cudadoc.tar.gz"
tar -xzf "${TMP_DIR}/cudadoc.tar.gz" -C "${TMP_DIR}"
SRC_DIR="$(find "${TMP_DIR}" -maxdepth 2 -type d -name "src" | head -n 1)"

mkdir -p "${LIB_DIR}" "${BIN_DIR}"
rm -rf "${LIB_DIR}/cudadoc"
cp -r "${SRC_DIR}/cudadoc" "${LIB_DIR}/cudadoc"

cat > "${BIN_DIR}/cudadoc" <<EOF
#!/usr/bin/env bash
exec env PYTHONPATH="${LIB_DIR}\${PYTHONPATH:+:\$PYTHONPATH}" python3 -m cudadoc "\$@"
EOF
chmod +x "${BIN_DIR}/cudadoc"

echo "Installed cudadoc to ${BIN_DIR}/cudadoc"
"${BIN_DIR}/cudadoc" --version

#!/usr/bin/env bash
# Install ~/.local/share/applications/*.desktop entries for HumanChessPlayer
# windows so GNOME / Linux desktops show distinct icons and dock grouping for:
#   - Control Center (hcp-controller)
#   - Model Explorer (hcp-model-explorer)
#   - Cheat Detection Diagnostic (hcp-cheat-detection)
#   - Xephyr Window (hcp-xephyr)
#
# Usage:
#   ./scripts/utilities/install_desktop_icons.sh
#   ./scripts/utilities/install_desktop_icons.sh --uninstall

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ICONS_DIR="${REPO_ROOT}/assets/icons"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

if [[ "${1:-}" == "--uninstall" ]]; then
    for name in hcp-controller hcp-model-explorer hcp-cheat-detection hcp-xephyr; do
        rm -f "${APPS_DIR}/${name}.desktop"
    done
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
    fi
    echo "Removed HumanChessPlayer desktop entries from ${APPS_DIR}."
    exit 0
fi

if [[ -x "${REPO_ROOT}/venv/bin/python" ]]; then
    PYTHON_EXE="${REPO_ROOT}/venv/bin/python"
else
    PYTHON_EXE="$(command -v python3)"
fi

mkdir -p "${APPS_DIR}"

cat > "${APPS_DIR}/hcp-controller.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=HumanChessPlayer Control Center
Comment=Launch and control HumanChessPlayer
Path=${REPO_ROOT}
Exec=${PYTHON_EXE} ${REPO_ROOT}/launcher.py
Icon=${ICONS_DIR}/controller.png
Terminal=false
StartupWMClass=hcp-controller
Categories=Game;BoardGame;
EOF

cat > "${APPS_DIR}/hcp-model-explorer.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=HumanChessPlayer Model Explorer
Comment=Inspect move probabilities and neural network evaluations
Path=${REPO_ROOT}
Exec=${PYTHON_EXE} ${REPO_ROOT}/model_gui/app.py
Icon=${ICONS_DIR}/model_explorer.png
Terminal=false
StartupWMClass=hcp-model-explorer
Categories=Game;BoardGame;
EOF

cat > "${APPS_DIR}/hcp-cheat-detection.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=HumanChessPlayer Cheat Detection
Comment=Bot human-likeness diagnostic and self-play simulator
Path=${REPO_ROOT}
Exec=${PYTHON_EXE} -m cheat_detection.gui
Icon=${ICONS_DIR}/cheat_detection.png
Terminal=false
StartupWMClass=hcp-cheat-detection
Categories=Game;BoardGame;
EOF

cat > "${APPS_DIR}/hcp-xephyr.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=HumanChessPlayer Xephyr
Comment=Nested X11 browser window for HumanChessPlayer
Exec=true
Icon=${ICONS_DIR}/xephyr.png
NoDisplay=true
StartupWMClass=hcp-xephyr
EOF

chmod 644 \
    "${APPS_DIR}/hcp-controller.desktop" \
    "${APPS_DIR}/hcp-model-explorer.desktop" \
    "${APPS_DIR}/hcp-cheat-detection.desktop" \
    "${APPS_DIR}/hcp-xephyr.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
fi

echo "Installed desktop entries in ${APPS_DIR}:"
ls -l "${APPS_DIR}"/hcp-*.desktop

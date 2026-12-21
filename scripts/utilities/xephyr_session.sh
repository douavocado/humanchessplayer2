#!/usr/bin/env bash
# Launch or manage a nested X11 (Xephyr) window for running HumanChessPlayer
# in the background without stealing focus or fighting your main cursor.
#
# Works on Linux under both Wayland (including Ubuntu 26.04+ where GNOME
# dropped Xorg) and X11. Not applicable to Windows.
#
# Usage:
#   scripts/utilities/xephyr_session.sh start [options]
#   scripts/utilities/xephyr_session.sh stop  [--display :2]
#   scripts/utilities/xephyr_session.sh status [--display :2]
#   scripts/utilities/xephyr_session.sh open-url [--display :2] --url URL
#
# Options:
#   --display :N        X11 display number to create (default: :2)
#   --size WxH          Virtual screen resolution (default: 1920x1080)
#   --browser NAME      Browser to launch: auto|chrome|firefox|none (default: auto)
#   --url URL           Initial URL to open (default: https://lichess.org)
#   --profile-dir DIR   Isolated browser profile directory
#                       (default: ~/.config/hcp-xephyr-<browser>)
#   --glamor            Force Xephyr -glamor 2D acceleration (off by default on Wayland)
#   --no-glamor         Disable Xephyr -glamor 2D acceleration (software outer blit)
#   --mute              Mute browser audio inside Xephyr (--mute-audio for Chrome/Chromium)

set -euo pipefail

DISPLAY_NUM=":2"
SCREEN_SIZE="1920x1080"
BROWSER="auto"
URL="https://lichess.org"
PROFILE_DIR=""
USE_GLAMOR="auto"
MUTE_AUDIO=false
ACTION="${1:-help}"

if [[ $# -gt 0 ]]; then
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --display)     DISPLAY_NUM="$2"; shift 2 ;;
        --size)        SCREEN_SIZE="$2"; shift 2 ;;
        --browser)     BROWSER="$2"; shift 2 ;;
        --url)         URL="$2"; shift 2 ;;
        --profile-dir) PROFILE_DIR="$2"; shift 2 ;;
        --glamor)      USE_GLAMOR="yes"; shift ;;
        --no-glamor)   USE_GLAMOR="no"; shift ;;
        --mute)        MUTE_AUDIO=true; shift ;;
        -h|--help)     ACTION="help"; shift ;;
        *)             echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

DISPLAY_TAG="${DISPLAY_NUM#:}"
PID_FILE="/tmp/hcp-xephyr-${DISPLAY_TAG}.pids"
OPENBOX_RC="/tmp/hcp-openbox-${DISPLAY_TAG}.xml"

usage() {
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
}

resolve_browser() {
    if [[ "$BROWSER" != "auto" ]]; then
        echo "$BROWSER"
        return
    fi
    if command -v google-chrome >/dev/null 2>&1; then
        echo "chrome"
    elif command -v chromium >/dev/null 2>&1 || command -v chromium-browser >/dev/null 2>&1; then
        echo "chromium"
    elif command -v firefox >/dev/null 2>&1; then
        echo "firefox"
    else
        echo "none"
    fi
}

is_running() {
    [[ -f "$PID_FILE" ]] || return 1
    local xpid
    xpid="$(head -n 1 "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$xpid" ]] && kill -0 "$xpid" 2>/dev/null
}

cmd_status() {
    if is_running; then
        echo "Xephyr session on DISPLAY=${DISPLAY_NUM} is RUNNING (PID file: ${PID_FILE})"
        while read -r pid; do
            [[ -n "$pid" ]] && ps -p "$pid" -o pid=,comm=,args= 2>/dev/null || true
        done < "$PID_FILE"
    else
        echo "Xephyr session on DISPLAY=${DISPLAY_NUM} is NOT running."
        return 1
    fi
}

cmd_stop() {
    if [[ ! -f "$PID_FILE" ]]; then
        echo "No PID file found for DISPLAY=${DISPLAY_NUM} (${PID_FILE})."
        return 0
    fi
    echo "Stopping Xephyr session on DISPLAY=${DISPLAY_NUM}..."
    # Kill in reverse order (browser -> openbox -> Xephyr)
    tac "$PID_FILE" | while read -r pid; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    sleep 0.4
    rm -f "$PID_FILE" "$OPENBOX_RC"
    echo "Stopped."
}

cmd_start() {
    if is_running; then
        echo "Xephyr session on DISPLAY=${DISPLAY_NUM} is already running."
        cmd_status
        return 0
    fi

    local missing=()
    command -v Xephyr >/dev/null 2>&1 || missing+=("xserver-xephyr")
    command -v openbox >/dev/null 2>&1 || missing+=("openbox")
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "Missing required packages: ${missing[*]}" >&2
        echo "Install with: sudo apt update && sudo apt install -y ${missing[*]}" >&2
        exit 1
    fi

    local width="${SCREEN_SIZE%x*}"
    local height="${SCREEN_SIZE#*x}"
    local chosen_browser
    chosen_browser="$(resolve_browser)"

    local is_wayland=false
    if [[ "${XDG_SESSION_TYPE:-}" == "wayland" || -n "${WAYLAND_DISPLAY:-}" ]]; then
        is_wayland=true
    fi

    local has_nvidia=false
    if [[ -e /dev/nvidiactl ]]; then
        has_nvidia=true
    fi

    local has_hw_vulkan=false
    local icd
    for icd in /usr/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json; do
        [[ -f "$icd" ]] || continue
        case "$(basename "$icd")" in
            *lvp*|*swiftshader*) continue ;;
            *) has_hw_vulkan=true; break ;;
        esac
    done

    local glamor_args=()
    if [[ "$USE_GLAMOR" == "yes" ]]; then
        glamor_args=("-glamor")
    elif [[ "$USE_GLAMOR" == "auto" ]] && ! $is_wayland && [[ -e /dev/dri/renderD128 ]] && Xephyr -help 2>&1 | grep -q -- "-glamor"; then
        # Skip Xephyr -glamor on Wayland: GNOME Mutter throttles occluded
        # GLX swaps to 1 Hz (stalling mouse drags by 3-4s when covered) and
        # NVIDIA explicit sync can deadlock on occlusion. Chrome/Chromium
        # still gets full hardware WebGL/WebGPU directly via ANGLE Vulkan.
        glamor_args=("-glamor")
    fi

    local xephyr_env=()
    if $has_nvidia; then
        # Prevent NVIDIA explicit-sync deadlock if --glamor is forced on Wayland.
        xephyr_env+=(__NV_DISABLE_EXPLICIT_SYNC=1)
    fi

    start_xephyr() {
        local extra=("$@")
        : > "$PID_FILE"
        echo "Starting Xephyr on DISPLAY=${DISPLAY_NUM} (${SCREEN_SIZE}x24${extra[*]:+, ${extra[*]}})..."
        env "${xephyr_env[@]}" Xephyr "$DISPLAY_NUM" -screen "${SCREEN_SIZE}x24" "${extra[@]}" -ac -name "hcp-xephyr" -title "HumanChessPlayer (${DISPLAY_NUM})" >/dev/null 2>&1 &
        local xpid=$!
        echo "$xpid" >> "$PID_FILE"

        # Wait briefly for Xephyr socket to accept connections
        for _ in $(seq 1 20); do
            if ! kill -0 "$xpid" 2>/dev/null; then
                rm -f "$PID_FILE"
                return 1
            fi
            if [[ -S "/tmp/.X11-unix/X${DISPLAY_TAG}" ]]; then
                return 0
            fi
            sleep 0.1
        done
        return 0
    }

    if ! start_xephyr "${glamor_args[@]}"; then
        if [[ ${#glamor_args[@]} -gt 0 && "$USE_GLAMOR" == "auto" ]]; then
            echo "Xephyr -glamor failed to start; falling back to software rendering..." >&2
            if ! start_xephyr; then
                echo "Error: Xephyr exited immediately. Is DISPLAY=${DISPLAY_NUM} already in use?" >&2
                exit 1
            fi
        else
            echo "Error: Xephyr exited immediately. Is DISPLAY=${DISPLAY_NUM} already in use?" >&2
            exit 1
        fi
    fi

    # Generate a temporary Openbox config that maximizes normal windows on map.
    # Chrome's --start-maximized is often ignored once a profile has saved window
    # bounds or if Chrome maps before Openbox finishes registering EWMH atoms.
    local base_rc=""
    if [[ -f "$HOME/.config/openbox/rc.xml" ]]; then
        base_rc="$HOME/.config/openbox/rc.xml"
    elif [[ -f "/etc/xdg/openbox/rc.xml" ]]; then
        base_rc="/etc/xdg/openbox/rc.xml"
    fi

    if [[ -n "$base_rc" ]] && grep -q "</applications>" "$base_rc"; then
        awk '
            /<\/applications>/ && !inserted {
                print "  <application type=\"normal\">"
                print "    <maximized>true</maximized>"
                print "  </application>"
                inserted = 1
            }
            { print }
        ' "$base_rc" > "$OPENBOX_RC"
    else
        cat > "$OPENBOX_RC" <<'OBEOF'
<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc">
  <applications>
    <application type="normal">
      <maximized>true</maximized>
    </application>
  </applications>
</openbox_config>
OBEOF
    fi

    DISPLAY="$DISPLAY_NUM" openbox --config-file "$OPENBOX_RC" >/dev/null 2>&1 &
    echo "$!" >> "$PID_FILE"

    # Wait for Openbox to register EWMH before launching the browser.
    if command -v xprop >/dev/null 2>&1; then
        for _ in $(seq 1 20); do
            if DISPLAY="$DISPLAY_NUM" xprop -root _NET_SUPPORTING_WM_CHECK 2>/dev/null | grep -q "window id"; then
                break
            fi
            sleep 0.1
        done
    else
        sleep 0.4
    fi

    if [[ "$chosen_browser" != "none" ]]; then
        local pdir="${PROFILE_DIR:-$HOME/.config/hcp-xephyr-${chosen_browser}}"
        mkdir -p "$pdir"
        local browser_env=(DISPLAY="$DISPLAY_NUM")
        if $has_nvidia; then
            browser_env+=(__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia)
        fi
        local chrome_gpu_args=()
        if $has_hw_vulkan; then
            chrome_gpu_args=(
                --use-gl=angle
                --use-angle=vulkan
                --enable-features=Vulkan
                --ignore-gpu-blocklist
            )
        fi
        local chrome_audio_args=()
        if $MUTE_AUDIO; then
            chrome_audio_args=(--mute-audio)
        fi
        case "$chosen_browser" in
            chrome)
                env "${browser_env[@]}" \
                google-chrome \
                    --ozone-platform=x11 \
                    --user-data-dir="$pdir" \
                    --window-position=0,0 \
                    --window-size="${width},${height}" \
                    --start-maximized \
                    "${chrome_gpu_args[@]}" \
                    "${chrome_audio_args[@]}" \
                    --disable-background-timer-throttling \
                    --disable-renderer-backgrounding \
                    --disable-backgrounding-occluded-windows \
                    "$URL" >/dev/null 2>&1 &
                echo "$!" >> "$PID_FILE"
                ;;
            chromium)
                local bin
                bin="$(command -v chromium || command -v chromium-browser)"
                env "${browser_env[@]}" \
                "$bin" \
                    --ozone-platform=x11 \
                    --user-data-dir="$pdir" \
                    --window-position=0,0 \
                    --window-size="${width},${height}" \
                    --start-maximized \
                    "${chrome_gpu_args[@]}" \
                    "${chrome_audio_args[@]}" \
                    --disable-background-timer-throttling \
                    --disable-renderer-backgrounding \
                    --disable-backgrounding-occluded-windows \
                    "$URL" >/dev/null 2>&1 &
                echo "$!" >> "$PID_FILE"
                ;;
            firefox)
                local ff_env=(DISPLAY="$DISPLAY_NUM" MOZ_ENABLE_WAYLAND=0)
                if $MUTE_AUDIO; then
                    ff_env+=(PULSE_SERVER=none)
                fi
                env "${ff_env[@]}" firefox \
                    --no-remote \
                    --profile "$pdir" \
                    --width "$width" \
                    --height "$height" \
                    "$URL" >/dev/null 2>&1 &
                echo "$!" >> "$PID_FILE"
                ;;
            *)
                echo "Unsupported browser: $chosen_browser (expected auto|chrome|firefox|none)" >&2
                cmd_stop
                exit 2
                ;;
        esac
        local mute_note=""
        if $MUTE_AUDIO; then
            mute_note=", audio muted"
        fi
        echo "Launched ${chosen_browser} inside DISPLAY=${DISPLAY_NUM} (profile: ${pdir}${mute_note})"
    fi

    cat <<EOF

Nested X11 session ready on DISPLAY=${DISPLAY_NUM}!
You can cover this window with other windows or move it to another workspace
while the bot plays (avoid minimizing it).

Next steps:
  # 1. Auto-calibrate while playing 1-2 games:
  DISPLAY=${DISPLAY_NUM} venv/bin/python -m auto_calibration.live_calibrator --profile xephyr --site lichess

  # 2. Run the bot:
  DISPLAY=${DISPLAY_NUM} venv/bin/python main.py --calibration-profile xephyr

  # 3. Tear down when finished:
  $0 stop --display ${DISPLAY_NUM}
EOF
}

cmd_open_url() {
    if ! is_running; then
        echo "Xephyr session on DISPLAY=${DISPLAY_NUM} is not running; starting it with ${URL}..."
        cmd_start
        return 0
    fi
    local chosen_browser
    chosen_browser="$(resolve_browser)"
    local pdir="${PROFILE_DIR:-$HOME/.config/hcp-xephyr-${chosen_browser}}"
    case "$chosen_browser" in
        chrome)
            DISPLAY="$DISPLAY_NUM" google-chrome --ozone-platform=x11 --user-data-dir="$pdir" "$URL" >/dev/null 2>&1 &
            ;;
        chromium)
            local bin
            bin="$(command -v chromium || command -v chromium-browser)"
            DISPLAY="$DISPLAY_NUM" "$bin" --ozone-platform=x11 --user-data-dir="$pdir" "$URL" >/dev/null 2>&1 &
            ;;
        firefox)
            DISPLAY="$DISPLAY_NUM" MOZ_ENABLE_WAYLAND=0 firefox --profile "$pdir" --new-tab "$URL" >/dev/null 2>&1 &
            ;;
        *)
            echo "Cannot open URL: unsupported browser '${chosen_browser}'" >&2
            return 2
            ;;
    esac
    echo "Opened ${URL} in ${chosen_browser} on DISPLAY=${DISPLAY_NUM}"
}

case "$ACTION" in
    start)          cmd_start ;;
    stop)           cmd_stop ;;
    status)         cmd_status ;;
    open-url)       cmd_open_url ;;
    help|-h|--help) usage ;;
    *)              echo "Unknown action: $ACTION" >&2; usage; exit 2 ;;
esac

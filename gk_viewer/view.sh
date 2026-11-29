#!/bin/bash
# Serve the Gkeyll run viewer and open it in the browser. Runs from this directory: the first run makes its Python
# environment here (.venv, from requirements.lock.txt); its settings (viewer.json: copy viewer.example.json; flux.env)
# and everything it writes (runs/) are here too, all ignored by git.
#   ./view.sh [run|edit] [--KEY VALUE ...]
#   ./view.sh                                    app view (controls in the sidebar, code hidden)
#   ./view.sh edit                               notebook view (every cell visible and editable)
#   ./view.sh --shot 203899 --frame 30 --qty T_elc        open on a shot, a frame and a quantity
#   ./view.sh --sim 'Sim 1' --run prod_D1_coll --frames 0:60 --probe 10,0,15 --tab Probe
#   ./view.sh --state runs/states/my_view.json   a view saved from the page (Save & export)
#   ./view.sh --path DIR --blocks 1-3 --cmp 'Sim 1/prod_coll'   any run directory, some blocks, another run over it
#                                                (or a directory of runs, or a simulation's with runs/ in it; the
#                                                sidebar's directory field changes it)
#   gk-viewer --path DIR                         the same from anywhere: gk-viewer is a link to this file, e.g.
#                                                ln -s "$PWD/view.sh" ~/.local/bin/gk-viewer
#   ./view.sh --flux                             log in to PPPL Flux first (password + Duo): Fetch from Flux works
#   ./view.sh --sync                             a mirror (viewer.json "remote", sync.py): log in to the machine that
#                                                holds the runs once, bring the runs here up to date, then the page's
#                                                Sync button uses that login
#   ./view.sh --help                             every key
#   OPEN=0 ./view.sh      do not open a browser: print the URL only
#   PORT=2750 ./view.sh   a fixed port (default: marimo picks a free one)
#   IDLE_STOP=60 ./view.sh   stop 60 s after the last page closed (default 15; 0: only Ctrl-C stops the viewer)
#   GK_VIEWER_DATA=DIR   the data directory: viewer.json (the simulations), flux.env, runs/ (default: here)
#   GK_VIEWER_VENV=DIR   the Python environment with the viewer's packages, requirements.lock.txt (default: ./.venv,
#                           made on the first run with PYTHON, default python3.12 or python3; 3.12 or newer)
# In a VS Code terminal, $BROWSER is VS Code's opener: the page opens on your own machine through the port VS Code
# forwards, in the browser named by the VS Code setting workbench.externalBrowser ("chrome" in this workspace's
# .vscode/settings.json). Elsewhere: forward the port with ssh -L and open the printed URL in Chrome.
# The access token stays on: anyone on a shared login node can reach 127.0.0.1. Closing the page (its tab, or the
# browser) stops the viewer IDLE_STOP seconds later and gives the terminal back; Ctrl-C stops it at once.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)  # through a link too: gk-viewer -> .../gk_viewer/view.sh
export GK_VIEWER_DATA=$(cd "${GK_VIEWER_DATA:-$HERE}" && pwd)
BIN=${GK_VIEWER_VENV:-$HERE/.venv}/bin
if [ ! -x "$BIN/marimo" ]; then
    [ -z "${GK_VIEWER_VENV:-}" ] || { echo "no marimo in $BIN: GK_VIEWER_VENV names no viewer venv" >&2; exit 2; }
    # the first run: the viewer's own environment here, its packages pinned (requirements.lock.txt)
    PY=${PYTHON:-$(command -v python3.12 || command -v python3 || true)}
    "${PY:-false}" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null ||
        { echo "the viewer needs Python 3.12 or newer: set PYTHON (found: ${PY:-none})" >&2; exit 2; }
    echo "First run: the viewer's Python environment in $HERE/.venv (a few minutes, once)"
    if ! { "$PY" -m venv "$HERE/.venv" && "$HERE/.venv/bin/pip" install -q -r "$HERE/requirements.lock.txt"; }; then
        rm -rf "$HERE/.venv"
        echo "could not make $HERE/.venv (above); nothing is left of it" >&2
        exit 2
    fi
fi
[ -e "$GK_VIEWER_DATA/viewer.json" ] ||
    echo "no viewer.json in $GK_VIEWER_DATA: the page opens with every panel empty; to fill it, copy viewer.example.json there and name your simulations (or --path DIR: one run)" >&2
MODE=run
case "${1:-}" in run|edit) MODE=$1; shift ;; esac
if [ "${1:-}" = -h ] || [ "${1:-}" = --help ]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"  # the header comment, all of it
    echo; echo "Keys (also the page's address, and a saved view):"
    cd "$HERE" && "$BIN/python" -c 'import viewer_state as vs
for k, (what, eg) in vs.KEYS.items(): print(f"  --{k:<7} {what}   e.g. --{k} {eg}")'
    exit 0
fi
# the view keys go to the notebook (mo.cli_args); a state file's path is made absolute before the cd below
ARGS=()
FLUX=0 SYNC=0
while [ $# -gt 0 ]; do
    case "$1" in
        --flux)  FLUX=1; shift ;;
        --sync)  SYNC=1; shift ;;
        --state) [ $# -ge 2 ] || { echo "--state needs a file" >&2; exit 2; }
                 [ -f "$2" ] || { echo "no state file $2" >&2; exit 2; }
                 ARGS+=(--state "$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"); shift 2 ;;
        --path|--cmp)   # a run directory: absolute before the cd below (a '<simulation>/<run>' cmp stays as it is)
                 [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
                 if [ -d "$2" ]; then ARGS+=("$1" "$(cd "$2" && pwd)"); else ARGS+=("$1" "$2"); fi; shift 2 ;;
        --*)     [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
                 ARGS+=("$1" "$2"); shift 2 ;;
        *)       echo "unexpected argument $1 (see ./view.sh --help)" >&2; exit 2 ;;
    esac
done
cd "$HERE"
mkdir -p runs "$GK_VIEWER_DATA/runs"
# simulations new under viewer.json's "discover" patterns join its "sims" before the page reads it (gkview.add_discovered)
"$BIN/python" -c 'import gkview as gv
for e in gv.add_discovered(gv.CONFIG_FILE): print(f"viewer.json: added {e[0]!r} ({e[1]}, run {e[2]}): {e[3]}")' ||
    echo "viewer.json's \"discover\" failed (above): the page opens with the simulations it names" >&2
SERVER= TAIL= LOG= FLUX_DIR= SYNC_DIR= REMOTE=
cleanup() {
    # the server stopped and gone before the terminal is back (its status, 143 after the kill, is not the viewer's)
    if [ -n "$SERVER" ]; then kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true; fi
    [ -n "$TAIL" ] && kill $TAIL 2>/dev/null
    [ -n "$LOG" ] && rm -f "$LOG"
    if [ -n "$FLUX_DIR" ]; then bash "$HERE/fetch_flux.sh" --logout "$FLUX_DIR/cm" || true; rm -rf "$FLUX_DIR"; fi
    if [ -n "$SYNC_DIR" ]; then ssh -S "$SYNC_DIR/cm" -O exit "$REMOTE" 2>/dev/null || true; rm -rf "$SYNC_DIR"; fi
}
trap cleanup EXIT
if [ "$FLUX" = 1 ]; then
    # one Flux login (fetch_flux.sh: through the socket the laptop forwards), kept for the viewer's Fetch button and
    # closed when the viewer stops; its control socket in a directory only you can open
    FLUX_DIR=$(mktemp -d /tmp/flux-cm.XXXXXX)
    echo "Flux login (password, then a Duo passcode, or 1 for a push):"
    if bash fetch_flux.sh --login "$FLUX_DIR/cm"; then
        export FLUX_CM=$FLUX_DIR/cm
    else
        echo "no Flux login: the viewer starts without it" >&2
        rm -rf "$FLUX_DIR"; FLUX_DIR=
    fi
fi
if [ "$SYNC" = 1 ]; then
    # one login to the machine that holds the runs (sync.py), kept for the page's Sync button and closed when the
    # viewer stops; its control socket in a directory only you can open
    REMOTE=$("$BIN/python" -c 'import sync; r = sync.remote(); print(r[0] if r else "")')
    if [ -z "$REMOTE" ]; then
        echo "--sync: viewer.json names no remote, or this machine is it: nothing to mirror" >&2
    else
        SYNC_DIR=$(mktemp -d /tmp/sync-cm.XXXXXX)
        echo "Login to $REMOTE (sync.py and the page's Sync button):"
        if ssh -x -M -S "$SYNC_DIR/cm" -f -N "$REMOTE"; then
            export SYNC_CM=$SYNC_DIR/cm
            "$BIN/python" sync.py || echo "sync.py failed: the viewer opens the runs as they are here" >&2
        else
            echo "no login to $REMOTE: the viewer opens the runs as they are here" >&2
            rm -rf "$SYNC_DIR"; SYNC_DIR=
        fi
    fi
fi
# the page's font and dark-mode surfaces, from the poster theme (gk_viewer.py loads runs/viewer.css, next to it)
"$BIN/python" -c 'import viewer_plots as vp; open("runs/viewer.css", "w").write(vp.page_css())'
LOG=$GK_VIEWER_DATA/runs/view_$$.log
# -y: Ctrl-C stops marimo at once, without asking
"$BIN/marimo" -y "$MODE" gk_viewer.py --headless --token ${PORT:+--port $PORT} -- "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER=$!
tail -n +1 -f "$LOG" &   # stopped with the server (cleanup): BSD tail (macOS) has no --pid
TAIL=$!
URL=
for _ in $(seq 600); do   # up to 60 s for the server to print its URL
    URL=$(grep -o 'http://[^ ]*access_token=[A-Za-z0-9_-]*' "$LOG" | head -1 || true)
    [ -n "$URL" ] && break
    kill -0 $SERVER 2>/dev/null || { echo "marimo exited" >&2; exit 1; }
    sleep 0.1
done
[ -n "$URL" ] || { echo "no URL from marimo after 60 s" >&2; exit 1; }
PORTNUM=$(echo "$URL" | sed -E 's|http://[^:]+:([0-9]+).*|\1|')
# VS Code's $BROWSER asks the window through the socket $VSCODE_IPC_HOOK_CLI. A terminal that VS Code revived after a
# window reload keeps the socket of the window before, gone since: then this user's other VS Code sockets here, newest
# first (one that is alive belongs to a window connected to this login node)
open_url() {
    "$BROWSER" "$1" >/dev/null 2>&1 && return 0
    [ -n "${VSCODE_IPC_HOOK_CLI:-}" ] || return 1
    local s
    for s in $(ls -t "$(dirname "$VSCODE_IPC_HOOK_CLI")"/vscode-ipc-*.sock 2>/dev/null); do
        [ "$s" = "$VSCODE_IPC_HOOK_CLI" ] && continue
        if VSCODE_IPC_HOOK_CLI=$s "$BROWSER" "$1" >/dev/null 2>&1; then
            echo "(opened through another VS Code socket: this terminal's is gone since a window reload)" >&2
            return 0
        fi
    done
    return 1
}
if [ "${OPEN:-1}" = 1 ] && [ -n "${BROWSER:-}" ]; then
    open_url "$URL" || echo "could not open a browser (a new VS Code terminal may): open $URL" >&2
elif [ "${OPEN:-1}" = 1 ]; then
    echo "No \$BROWSER here (not a VS Code terminal). On your machine:"
    echo "  ssh -L $PORTNUM:localhost:$PORTNUM $(hostname)    then open in Chrome:  $URL"
fi
# The viewer stops when its last page has closed. An open page holds a websocket to the server, which marimo pings
# every second (ws_ping_interval=1); the HTTP connections a browser keeps for reuse sit idle, and marimo keeps them for
# 300 s (timeout_keep_alive), after the tab is closed too. So a page is open while a connection to the server's port
# has sent within 5 s (ss -i: lastsnd, in ms). After the first page connected, IDLE_STOP seconds with none (a reload
# reconnects within a second or two) stop it as Ctrl-C does (cleanup). Without ss (macOS: lsof) any established
# connection counts, and a closed page is seen once the browser drops its idle ones; with neither, only Ctrl-C stops it.
page_open() {
    if command -v ss >/dev/null; then
        ss -Htin state established "( sport = :$PORTNUM )" 2>/dev/null |
            grep -o 'lastsnd:[0-9]*' | awk -F: '$2 < 5000 { open = 1 } END { exit !open }'
    else
        lsof -nP -iTCP:"$PORTNUM" -sTCP:ESTABLISHED >/dev/null 2>&1
    fi
}
IDLE_STOP=${IDLE_STOP:-15}
seen=0 idle=0
while kill -0 $SERVER 2>/dev/null; do
    sleep 1
    [ "$IDLE_STOP" = 0 ] && continue
    if page_open; then
        seen=1 idle=0
    elif [ $seen = 1 ]; then
        idle=$((idle + 1))
        if [ $idle -ge "$IDLE_STOP" ]; then
            echo "no page open for $IDLE_STOP s: the viewer stops (IDLE_STOP=0 ./view.sh keeps it until Ctrl-C)"
            exit 0
        fi
    fi
done
wait $SERVER

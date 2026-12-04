#!/usr/bin/env bash
# Preview only: use with an OBS "Window Capture" source.
exec "$(dirname "${BASH_SOURCE[0]}")/AVVIA_LINUX.sh" --no-virtual-camera "$@"

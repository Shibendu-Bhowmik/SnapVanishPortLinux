#!/usr/bin/env bash
# Requires the v4l2loopback kernel module (see README section "Linux").
exec "$(dirname "${BASH_SOURCE[0]}")/AVVIA_LINUX.sh" --virtual-camera "$@"

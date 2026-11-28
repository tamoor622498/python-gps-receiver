#!/bin/sh
set -eu

# Use the host device's numeric group, then run the dev shell as the host user.
render_gid=$(stat -c '%g' /dev/dri/renderD128)
exec setpriv --reuid "$DEV_UID" --regid "$DEV_GID" --groups "$render_gid" -- "$@"

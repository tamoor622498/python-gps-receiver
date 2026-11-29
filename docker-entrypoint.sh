#!/bin/sh
set -eu

# Run as the host user so files created in the workspace have the right owner.
exec setpriv --reuid "$DEV_UID" --regid "$DEV_GID" --clear-groups -- "$@"

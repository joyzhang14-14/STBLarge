#!/bin/zsh
# Runs a command holding the machine's one-engine-run lock (/tmp/dsv41-engine.lock): waits until mkdir succeeds,
# removes it when the command ends (also on failure or interrupt).
until mkdir /tmp/dsv41-engine.lock 2>/dev/null; do sleep 5; done
trap 'rmdir /tmp/dsv41-engine.lock 2>/dev/null' EXIT INT TERM
"$@"

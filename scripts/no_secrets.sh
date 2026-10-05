#!/usr/bin/env bash
if git grep -nE 'AIza[0-9A-Za-z_-]{35}' -- . ':!requirements.lock' ; then
  echo "Possible Google API key committed"; exit 1
fi

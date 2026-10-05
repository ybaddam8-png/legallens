#!/usr/bin/env bash
status=0
if git grep -nE 'AIza[0-9A-Za-z_-]{35}' -- . ':!requirements.lock'; then
  echo "Possible Google API key committed"; status=1
fi
if [ -f .env ]; then
  while IFS='=' read -r k v; do
    v="${v%\"}"; v="${v#\"}"
    case "$k" in
      *KEY*|*TOKEN*|*SECRET*)
        if [ -n "$v" ] && git grep -qF -- "$v" -- . ':!.env'; then
          echo "Value of $k from .env found in tracked files"; status=1
        fi;;
    esac
  done < .env
fi
exit $status

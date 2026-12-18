#!/usr/bin/env bash
# Run in a dedicated bare repo. The two remotes are configured by the operator.
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
[[ $(git rev-parse --is-bare-repository) == true ]]
if (( $# == 0 )); then set -- main; fi
for branch in "$@"; do
    git check-ref-format --branch "$branch" >/dev/null
    ref="refs/heads/$branch"
    # A reviewed topic may have been retired after merge. Keep its archive.
    if [[ "$branch" != main ]]; then
        git ls-remote --exit-code github "$ref" >/dev/null || {
            status=$?
            if (( status == 2 )); then
                echo "Skipping retired branch $branch"
                continue
            fi
            exit "$status"
        }
    fi
    # Refuse upstream rewrites as well as divergent histories on the mirror.
    git fetch --no-tags github "$ref:$ref"
    git -c push.followTags=false push forgejo "$ref:$ref"
done

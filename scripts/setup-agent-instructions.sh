#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$script_dir/.."

if [[ ! -f AGENTS.md || -L AGENTS.md ]]; then
    printf 'Expected AGENTS.md to be a regular file at the repository root.\n' >&2
    exit 1
fi

if [[ -L .github || ( -e .github && ! -d .github ) ]]; then
    printf 'Cannot use .github as the Copilot instructions directory.\n' >&2
    exit 1
fi

paths=(".github/copilot-instructions.md" "CLAUDE.md" "GEMINI.md")
targets=("../AGENTS.md" "AGENTS.md" "AGENTS.md")

for index in "${!paths[@]}"; do
    path="${paths[index]}"
    target="${targets[index]}"
    if [[ -L "$path" ]]; then
        if [[ "$(readlink "$path")" != "$target" ]]; then
            printf 'Conflict at %s. Expected a link to %s.\n' "$path" "$target" >&2
            exit 1
        fi
    elif [[ -e "$path" ]]; then
        printf 'Conflict at %s. Move the existing file or directory before retrying.\n' "$path" >&2
        exit 1
    fi
done

mkdir -p .github
for index in "${!paths[@]}"; do
    path="${paths[index]}"
    target="${targets[index]}"
    if [[ ! -L "$path" ]]; then
        ln -s "$target" "$path"
    fi
    printf '%s -> %s\n' "$path" "$target"
done

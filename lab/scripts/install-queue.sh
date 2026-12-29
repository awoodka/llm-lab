#!/bin/bash
# install-queue.sh tbench|evals COMMIT [--copy-only]: put a queue in place, without starting it. `tbench` is Terminal-Bench,
# `evals` is every other benchmark.
#
# The queue runs from its own copy of the lab at COMMIT, so later edits can't reach a run that takes days. The copy
# shares the original's state, runs and settings.yaml: it is the same GPU lock, the same lab mode and the same site.
# Then it installs both systemd units (needs sudo) and enables the queue at boot. Safe to run again at any time;
# it refuses while a queue is running.
set -euo pipefail

die() { echo "install-queue: $*" >&2; exit 1; }

[ $# -ge 2 ] && [ $# -le 3 ] && [[ $1 =~ ^(tbench|evals)$ ]] && [ "${3:---copy-only}" = --copy-only ] ||
  die "usage: $0 tbench|evals COMMIT [--copy-only]"
QUEUE=$1
ORIGINAL=${LAB_ORIGINAL:-/home/alex/llm-lab}
COPY=${LAB_COPY:-/home/alex/$QUEUE/lab-run}
UNITS=("lab-$QUEUE.service" "lab-$QUEUE-failed.service")
commit=$(git -C "$ORIGINAL" rev-parse --verify --quiet "$2^{commit}") || die "$ORIGINAL has no commit $2"

# Held until this script ends, so a queue can't start on a half-made copy.
mkdir -p "$ORIGINAL/lab/state/$QUEUE" "$ORIGINAL/lab/runs"
exec 9>>"$ORIGINAL/lab/state/$QUEUE/lock"
flock -n 9 || die "a queue is running; stop it first (sudo systemctl stop lab-$QUEUE)"
# Between a crash and its restart the unit holds no lock, but it is not idle either.
case $(systemctl is-active "lab-$QUEUE.service" || true) in
  active | activating | deactivating | reloading) die "lab-$QUEUE.service is not stopped (sudo systemctl stop lab-$QUEUE)" ;;
esac

if [ ! -e "$COPY" ]; then
  # Made beside its place and moved there whole, so a run that was cut short leaves nothing that looks finished.
  git -C "$ORIGINAL" worktree remove --force "$COPY.new" 2>/dev/null || true
  git -C "$ORIGINAL" worktree prune
  git -C "$ORIGINAL" worktree add --quiet --detach "$COPY.new" "$commit"
  git -C "$ORIGINAL" worktree move "$COPY.new" "$COPY"
fi
[ -z "$(git -C "$COPY" status --porcelain --untracked-files=no)" ] || die "$COPY has local changes; it is meant to be a fixed copy"
git -C "$COPY" checkout --quiet --detach "$commit"

for shared in state runs settings.yaml; do
  ln -sfnT "$ORIGINAL/lab/$shared" "$COPY/lab/$shared"
done

(cd "$COPY/lab" && uv sync --frozen --no-dev --quiet)
"$COPY/lab/.venv/bin/lab" "$QUEUE" --help >/dev/null || die "the copy's lab command does not run"
echo "$COPY is at $commit"
[ "${3:-}" != --copy-only ] || exit 0

for unit in "${UNITS[@]}"; do
  sudo install -m 0644 "$COPY/lab/systemd/$unit" "/etc/systemd/system/$unit"
done
sudo systemctl daemon-reload
# Enabled, because lab mode outlives a reboot: a queue that didn't come back would leave chat off for good.
sudo systemctl enable "lab-$QUEUE.service"
echo "installed. Start it with: sudo systemctl start lab-$QUEUE"

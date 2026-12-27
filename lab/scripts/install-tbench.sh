#!/bin/bash
# install-tbench.sh COMMIT [--copy-only]: put the Terminal-Bench queue in place, without starting it.
#
# The queue runs from its own copy of the lab at COMMIT, so later edits can't reach a run that takes days. The copy
# shares the original's state, runs and settings.yaml: it is the same GPU lock, the same lab mode and the same site.
# Then it installs both systemd units (needs sudo) and enables the queue at boot. Safe to run again at any time;
# it refuses while a queue is running.
set -euo pipefail

ORIGINAL=${LAB_ORIGINAL:-/home/alex/llm-lab}
COPY=${LAB_COPY:-/home/alex/tbench/lab-run}
UNITS=(lab-tbench.service lab-tbench-failed.service)

die() { echo "install-tbench: $*" >&2; exit 1; }

[ $# -ge 1 ] && [ $# -le 2 ] && [ "${2:---copy-only}" = --copy-only ] || die "usage: $0 COMMIT [--copy-only]"
commit=$(git -C "$ORIGINAL" rev-parse --verify --quiet "$1^{commit}") || die "$ORIGINAL has no commit $1"

# Held until this script ends, so a queue can't start on a half-made copy.
mkdir -p "$ORIGINAL/lab/state/tbench" "$ORIGINAL/lab/runs"
exec 9>>"$ORIGINAL/lab/state/tbench/lock"
flock -n 9 || die "a queue is running; stop it first (sudo systemctl stop lab-tbench)"
# Between a crash and its restart the unit holds no lock, but it is not idle either.
case $(systemctl is-active lab-tbench.service || true) in
  active | activating | deactivating | reloading) die "lab-tbench.service is not stopped (sudo systemctl stop lab-tbench)" ;;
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
"$COPY/lab/.venv/bin/lab" tbench --help >/dev/null || die "the copy's lab command does not run"
echo "$COPY is at $commit"
[ "${2:-}" != --copy-only ] || exit 0

for unit in "${UNITS[@]}"; do
  sudo install -m 0644 "$COPY/lab/systemd/$unit" "/etc/systemd/system/$unit"
done
sudo systemctl daemon-reload
# Enabled, because lab mode outlives a reboot: a queue that didn't come back would leave chat off for good.
sudo systemctl enable lab-tbench.service
echo "installed. Start it with: sudo systemctl start lab-tbench"

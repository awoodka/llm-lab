#!/usr/bin/env bash
# Prove the public side of LLM Lab is safe. Run by deploy.sh, and every 10 minutes from the app user's crontab:
#   */10 * * * * <app dir>/repo/deploy/check-public.sh --chat-only >> <app dir>/logs/public-check.log 2>&1
#
# The chat (CHAT_HOST): unauthenticated requests, even with a forged Access header, must be redirected to Cloudflare
#   Access. Any other answer (including a 5xx), seen twice in a row, means the chat, which has no login, may be
#   reachable, so it is disconnected from Caddy's network. A later run that sees Access working again reconnects it,
#   but only if this script was the one that disconnected it. If public DNS says the hostname doesn't exist, the chat
#   has been switched off, and that's ok.
# The site (SITE_HOST), once Caddy routes it: /api must answer 404 and the homepage must not mention a
#   tailnet address. Otherwise the site is disconnected from Caddy's network (deploy.sh reattaches it).
# Names are resolved with Cloudflare's DNS-over-HTTPS (1.1.1.1), so the host's own resolver trouble can't skip a check.
# The hostnames and the edge Caddyfile come from the app's .env (see env.example).
# Exit: 0 ok, 1 something was exposed (and cut off), 75 a check couldn't finish (lookup or network failure, site 5xx,
#   or a setting missing from .env).
# Usage: check-public.sh [--chat-only] [--dry-run]    (--dry-run reports without disconnecting or reconnecting)
set -Euo pipefail

DEPLOY=$(cd "$(dirname "$0")" && pwd)
. "$DEPLOY/env.sh"
load_env "$ENV_FILE" SITE_HOST CHAT_HOST EDGE_CADDYFILE || exit 75

CHAT=$CHAT_HOST
SITE=$SITE_HOST
DOH=${DOH:-https://1.1.1.1/dns-query}
ACCESS_REDIRECT='^30[1237] https://[a-z0-9-]+\.cloudflareaccess\.com/'
RETRY_AFTER_S=${RETRY_AFTER_S:-30}
CUT_MARK=${CUT_MARK:-$APP_DIR/logs/chat-cut-off}

chat_only=false
dry_run=false
for arg in "$@"; do
  case $arg in
    --chat-only) chat_only=true ;;
    --dry-run) dry_run=true ;;
    *) echo "usage: $0 [--chat-only] [--dry-run]" >&2; exit 2 ;;
  esac
done

log() { echo "$(date '+%Y-%m-%dT%H:%M:%S%z') $*"; }
answer() { curl -sS -m 15 --doh-url "$DOH" -o /dev/null -w '%{http_code} %{redirect_url}' "$@" 2>/dev/null || true; }
# Public DNS status of $1 over DoH: 0 exists, 3 doesn't exist, empty or anything else means we couldn't tell.
dns_status() {
  curl -sS -m 10 -H 'accept: application/dns-json' "$DOH?name=$1&type=A" 2>/dev/null \
    | grep -oE '"Status": ?[0-9]+' | grep -oE '[0-9]+$' || true
}
# The chat's containers: all of ours but the site. After a deploy that stopped halfway, or a rollback, the chat that is
# running isn't the one this version starts, and it needs cutting off all the same.
chats() { docker ps -a --filter label=com.docker.compose.project=llmlab --format '{{.Names}}' | grep -vx llmlab-site-1; }
on_edge() { docker network inspect edge --format '{{range .Containers}}{{.Name}} {{end}}' | tr ' ' '\n' | grep -qx "$1"; }
# Succeeds only if it was this call that cut $1 off.
cut_off() {
  if $dry_run; then
    log "dry run: would disconnect $1 from edge"
    return 1
  elif docker network disconnect edge "$1" 2>/dev/null; then
    log "disconnected $1 from edge"
  else
    log "$1 was not on edge"
    return 1
  fi
}

# One pass over the chat: fills bad[] with answers that aren't an Access redirect, and sets unreachable on network errors.
chat_round() {
  bad=()
  unreachable=false
  for path in / /chats /hosting /static/chat.js; do
    got=$(answer "https://$CHAT$path")
    if [[ $got == 000* ]]; then
      unreachable=true
    elif [[ ! $got =~ $ACCESS_REDIRECT ]]; then
      bad+=("$path answered '$got'")
    fi
  done
  got=$(answer -H 'Cf-Access-Jwt-Assertion: forged' -b 'CF_Authorization=forged' "https://$CHAT/")
  if [[ $got == 000* ]]; then
    unreachable=true
  elif [[ ! $got =~ $ACCESS_REDIRECT && ! $got =~ ^403 ]]; then
    bad+=("/ with a forged Access header answered '$got'")
  fi
}

status=0

# -- chat ---------------------------------------------------------------------------------------------------
dns=$(dns_status "$CHAT")
if [ "$dns" = 3 ]; then
  log "ok: $CHAT does not exist in public DNS (chat switched off)"
elif [ "$dns" != 0 ]; then
  log "WARN could not look up $CHAT over DNS-over-HTTPS; nothing checked, nothing changed"
  status=75
else
  chat_round
  if [ ${#bad[@]} -gt 0 ]; then
    log "unexpected answers from $CHAT; checking again in ${RETRY_AFTER_S}s"
    sleep "$RETRY_AFTER_S"
    chat_round
  fi
  if [ ${#bad[@]} -gt 0 ]; then
    for b in "${bad[@]}"; do log "FAIL $CHAT$b; expected a Cloudflare Access redirect"; done
    for name in $(chats); do cut_off "$name" && echo "$name" >> "$CUT_MARK"; done
    exit 1
  elif $unreachable; then
    log "WARN $CHAT was unreachable for some checks; nothing changed"
    status=75
  else
    log "ok: $CHAT requires Cloudflare Access"
    for name in $(cat "$CUT_MARK" 2>/dev/null); do
      if $dry_run; then
        log "dry run: would reconnect $name to edge"
      elif on_edge "$name" || docker network connect --alias "${name%-1}" edge "$name"; then
        sed -i "/^$name\$/d" "$CUT_MARK"
        log "reconnected $name to edge: Access is enforced again"
      fi
    done
  fi
fi

$chat_only && exit $status

# -- site ---------------------------------------------------------------------------------------------------
if ! grep -q '# >>> llmlab' "$EDGE_CADDYFILE" 2>/dev/null; then
  log "ok: $SITE is not routed by Caddy yet"
  exit $status
fi

bad=()
for method in GET POST PUT; do
  got=$(answer -X "$method" -H 'Authorization: Bearer bogus' "https://$SITE/api/ingest")
  code=${got%% *}
  case $code in
    404) ;;
    000 | 5??) log "WARN $method $SITE/api/ingest answered $code"; status=75 ;;
    *) bad+=("$method /api/ingest answered $code; expected 404") ;;
  esac
done
home=$(curl -sS -m 15 --doh-url "$DOH" "https://$SITE/" 2>/dev/null || true)
[[ $home == *ts.net* ]] && bad+=("the homepage mentions a tailnet address")
[[ $home == *'<h1>Local Inference</h1>'* ]] || { log "WARN $SITE homepage did not render"; status=75; }

if [ ${#bad[@]} -gt 0 ]; then
  for b in "${bad[@]}"; do log "FAIL $SITE: $b"; done
  cut_off llmlab-site-1
  exit 1
fi
[ "$status" = 0 ] && log "ok: $SITE serves pages and no API"
exit $status

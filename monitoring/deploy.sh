#!/usr/bin/env bash
set -Eeuo pipefail

commit="${1:?Missing commit}"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]

base=/opt/football-monitoring
credentials=/etc/football-monitoring/grafana.env
repository=https://github.com/saadid10/Football_Tactical_AI.git

test "$(id -u)" -eq 0
test -s "$credentials"

unset GRAFANA_ADMIN_PASSWORD

install -d -m 755 "$base" "$base/releases"

exec 9>"$base/deployment.lock"
flock -n 9

python3 - "$commit" <<'PY_STATE'
import json
import sys

with open("/home/azureuser/football-deployment/last-deployment.json") as source:
    state = json.load(source)

if state.get("commit") != sys.argv[1]:
    raise SystemExit("Application commit does not match monitoring commit")
PY_STATE

work="$(mktemp -d "$base/staging.XXXXXX")"
release=""
previous=""
switched=0

if [ -L "$base/current" ]; then
    previous="$(readlink -f "$base/current")"
    test -f "$previous/compose.yml"
fi

compose() {
    local directory="$1"
    shift
    docker compose \
        --project-name football-monitoring \
        --env-file "$credentials" \
        -f "$directory/compose.yml" "$@"
}

cleanup() {
    local result=$?
    trap - EXIT

    if [ "$result" -ne 0 ]; then
        echo FOOTBALL_MONITORING_FAILED >&2

        if [ "$switched" -eq 1 ]; then
            if [ -n "$previous" ]; then
                compose "$previous" up -d --force-recreate \
                    --remove-orphans --pull never \
                    || echo MONITORING_ROLLBACK_FAILED >&2
            else
                compose "$release" down \
                    || echo MONITORING_CLEANUP_FAILED >&2
            fi
        fi
    fi

    rm -rf -- "$work"
    exit "$result"
}

trap cleanup EXIT

export GIT_TERMINAL_PROMPT=0

git init -q "$work/source"

git -C "$work/source" fetch --quiet --depth 1 "$repository" "$commit"
git -C "$work/source" checkout --quiet --detach FETCH_HEAD

test "$(git -C "$work/source" rev-parse HEAD)" = "$commit"

release="$(mktemp -d "$base/releases/$commit.XXXXXX")"
chmod 755 "$release"

cp -a "$work/source/monitoring/." "$release/"

compose "$release" config --quiet
compose "$release" pull

compose "$release" run --rm --no-deps \
    --entrypoint /bin/promtool prometheus \
    check config /etc/prometheus/prometheus.yml

switched=1

compose "$release" up -d --force-recreate \
    --remove-orphans --pull never

prom_count() {
    curl -fsS --max-time 5 --get \
        --data-urlencode "query=$1" \
        http://127.0.0.1:9090/api/v1/query |
        python3 -c '
import json
import sys

data = json.load(sys.stdin)
results = data.get("data", {}).get("result", [])
ok = (
    data.get("status") == "success"
    and len(results) == 1
    and float(results[0]["value"][1]) == float(sys.argv[1])
)
sys.exit(0 if ok else 1)
' "$2"
}

verify() {
    curl -fsS --max-time 5 \
        http://127.0.0.1:9090/-/ready >/dev/null &&
    curl -fsS --max-time 5 \
        http://127.0.0.1:3000/grafana/api/health |
        python3 -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("database") == "ok" else 1)' &&
    prom_count 'count(up == 1)' 5 &&
    prom_count 'sum(probe_success)' 2
}

ready=0

for attempt in $(seq 1 45); do
    if verify >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 4
done

test "$ready" -eq 1

ln -s "$release" "$work/current"
mv -Tf "$work/current" "$base/current"

switched=0

printf 'FOOTBALL_MONITORING_OK %s\n' "$commit"

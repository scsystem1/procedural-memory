#!/usr/bin/env bash
# Dedicated private Linux benchmark host. Run as the same Docker user for all commands.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${WEBARENA_HOME:-"$HOME/.local/share/pm-webarena"}
mode=${1:-help}
case "$mode" in
    start) SITE_IP=${2:?supply the server private IPv4 address} ;;
    check|reset-gitlab|reset) SITE_IP=$(cat "$root/site-ip") ;;
    *) echo "Usage: $0 start PRIVATE_IP | check | reset-gitlab | reset"; exit 2 ;;
esac
python3 - "$SITE_IP" <<'PY'
import ipaddress, sys
ip = ipaddress.IPv4Address(sys.argv[1])
if not any(ip in ipaddress.ip_network(c) for c in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
    raise SystemExit("Use a private address on a dedicated benchmark host.")
PY
export SITE_IP MAP_DIR="$root/openstreetmap-website"
[[ -f "$MAP_DIR/config/settings.yml" ]] || { echo "Run prepare.sh first" >&2; exit 1; }
host="http://$SITE_IP"
label=pm.webarena.owner
map_compose() { docker compose -p pm-webarena-map -f "$here/map.yml" "$@"; }

wait_site() {
    local url="$host:$1"
    for ((i=0; i<120; i++)); do
        if curl -fsS --max-time 5 -o /dev/null "$url" 2>/dev/null; then
            echo "Ready: $url"
            return
        fi
        sleep 4
    done
    echo "Timed out: $url" >&2
    return 1
}

remove_managed() {
    if docker container inspect "$1" >/dev/null 2>&1; then
        [[ $(docker inspect -f '{{index .Config.Labels "pm.webarena.owner"}}' "$1") == "$root" ]] ||
            { echo "Refusing to replace unmanaged $1" >&2; exit 1; }
        docker rm -fv "$1"
    fi
}

start_gitlab() {
    docker run -d --name pm-gitlab --label "$label=$root" -p "$SITE_IP:8023:8023" \
        gitlab-populated-final-port8023 /opt/gitlab/embedded/bin/runsvdir-start
    wait_site 8023/users/sign_in
    docker exec pm-gitlab sed -i "s|^external_url.*|external_url '$host:8023'|" /etc/gitlab/gitlab.rb
    docker exec pm-gitlab bash -c 'echo "puma[\"worker_processes\"] = 4" >> /etc/gitlab/gitlab.rb'
    docker exec pm-gitlab gitlab-ctl reconfigure
    wait_site 8023/users/sign_in
}

configure_shop() {
    local container=$1 port=$2 cli=/var/www/magento2/bin/magento
    wait_site "$port"
    if [[ "$container" == pm-shopping-admin ]]; then
        docker exec "$container" php "$cli" config:set admin/security/password_is_forced 0
        docker exec "$container" php "$cli" config:set admin/security/password_lifetime 0
    fi
    docker exec "$container" php "$cli" setup:store-config:set --base-url="$host:$port"
    # Read the fixture database settings inside the container.
    docker exec "$container" php -r '
        $cfg = require "/var/www/magento2/app/etc/env.php";
        $db = $cfg["db"]["connection"]["default"];
        $pdo = new PDO("mysql:host=".$db["host"].";dbname=".$db["dbname"], $db["username"], $db["password"]);
        $pdo->setAttribute(PDO::ATTR_ERRMODE, PDO::ERRMODE_EXCEPTION);
        $pdo->prepare("UPDATE core_config_data SET value=? WHERE path=?")->execute([$argv[1], "web/secure/base_url"]);
    ' "$host:$port/"
    docker exec "$container" php "$cli" cache:flush
}

if [[ "$mode" == reset-gitlab ]]; then
    remove_managed pm-gitlab
    start_gitlab
    exit 0
fi
if [[ "$mode" == reset ]]; then
    for site in pm-gitlab pm-shopping pm-shopping-admin; do remove_managed "$site"; done
    map_compose down --volumes
fi
if [[ "$mode" != check ]]; then
    docker run -d --name pm-shopping --label "$label=$root" -p "$SITE_IP:8082:80" shopping_final_0712
    docker run -d --name pm-shopping-admin --label "$label=$root" -p "$SITE_IP:8083:80" shopping_admin_final_0719
    printf '%s\n' "$SITE_IP" > "$root/site-ip"
    map_compose up -d --pull never
    start_gitlab
    configure_shop pm-shopping 8082
    configure_shop pm-shopping-admin 8083
    map_compose exec -T web bin/rails db:migrate RAILS_ENV=development
fi
for endpoint in 443 8082 8083/admin 8023/users/sign_in; do wait_site "$endpoint"; done

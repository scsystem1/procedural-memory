#!/usr/bin/env bash
# Run once on an isolated Linux x86-64 machine. Only the four selected sites.
set -euo pipefail
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo "Requires Linux x86_64" >&2; exit 1; }
docker compose version
root=${WEBARENA_HOME:-"$HOME/.local/share/pm-webarena"}
mkdir -p "$root/archives"
cd "$root"
root=$PWD

# These are the original drive IDs listed in web-arena-x/webarena/environment_docker.
# Pre-staged archives are supported when Google limits downloads.
load_site() {
    local image=$1 id=$2 file="archives/$1.tar"
    if docker image inspect "$image" >/dev/null 2>&1; then return; fi
    if [[ ! -s "$file" ]]; then
        if [[ ! -x download-venv/bin/gdown ]]; then
            python3 -m venv download-venv
            download-venv/bin/python -m pip install 'gdown==5.2.0'
        fi
        download-venv/bin/gdown --continue "https://drive.google.com/uc?id=$id" -O "$file.part"
        mv "$file.part" "$file"
    fi
    docker load --input "$file"
    docker image inspect "$image" >/dev/null
}
load_site shopping_final_0712 1gxXalk9O0p9eu1YkIJcmZta1nvvyAJpA
load_site shopping_admin_final_0719 1See0ZhJRw0WTTL9y8hFlgaduwPZ_nGfd
load_site gitlab-populated-final-port8023 19W8qM0DPyRvWCLyQe0qtnCWAHGruolMR

# Original Zenodo map snapshot. Verify each archive before use.
map_archive() {
    local file="$1.tar.gz"
    if [[ ! -s "archives/$file" ]]; then
        curl -fL --retry 4 -C - -o "archives/$file.part" "https://zenodo.org/records/12636845/files/$file"
        mv "archives/$file.part" "archives/$file"
    fi
    echo "$2  archives/$file" | md5sum -c -
}
map_archive openstreetmap-website-db a93ef4f0560d55234099a73137d5266d
map_archive openstreetmap-website-web d3564d63255077ac7dcc05e5d42b5c00
map_archive openstreetmap-website 2f4423c7d4982246825fec3bd03ce9de
for image in openstreetmap-website-db openstreetmap-website-web; do
    docker image inspect "$image" >/dev/null 2>&1 || docker load --input "archives/$image.tar.gz"
    docker image inspect "$image" >/dev/null
done
if [[ ! -d openstreetmap-website ]]; then tar -xzf archives/openstreetmap-website.tar.gz; fi
cd openstreetmap-website

# Use BrowserGym's map patches, pinned by commit, with no exposed Postgres port.
templates=https://raw.githubusercontent.com/gasse/webarena-setup/8d0e0a20d50e4a8c02d1520195182e19fc3c080f/webarena/openstreetmap-templates
curl --retry 4 -fsSL "$templates/leaflet.osm.js" -o vendor/assets/leaflet/leaflet.osm.js
curl --retry 4 -fsSL "$templates/fossgis_osrm.js" |
    sed 's/__OSMCarSuffix__/\/routed-car/g; s/__OSMBikeSuffix__/\/routed-bike/g; s/__OSMFootSuffix__/\/routed-foot/g' >app/assets/javascripts/index/directions/fossgis_osrm.js
sed -i -e 's|nominatim_url:.*|nominatim_url: "https://nominatim.openstreetmap.org/"|' \
       -e 's|fossgis_osrm_url:.*|fossgis_osrm_url: "https://routing.openstreetmap.de"|' config/settings.yml
echo "Images and map files ready in $root"

#!/usr/bin/env bash
# deploy/setup.sh — one-shot server provisioning for orikta.scouting
#
# Run ON THE VPS as root, AFTER the code has been rsynced to /opt/orikta:
#
#   rsync -az --delete \
#     --exclude .git --exclude .venv --exclude __pycache__ \
#     --exclude .pytest_cache --exclude .claude --exclude .vscode \
#     --exclude .DS_Store --exclude archive --exclude .cache \
#     ./ root@VPS_IP:/opt/orikta/
#
#   ssh root@VPS_IP 'bash /opt/orikta/deploy/setup.sh'
#
# TLS (certbot) runs LAST and only after the DNS A record for
# qa.modular-ai.eu points at this server — see the bottom of this script.

set -euo pipefail

APP_DIR=/opt/orikta
APP_USER=orikta
DOMAIN=qa.modular-ai.eu
CERTBOT_EMAIL=lr.baesen@gmail.com

[[ $EUID -eq 0 ]] || { echo "Run as root"; exit 1; }
[[ -f "$APP_DIR/server.py" ]] || { echo "Code not rsynced to $APP_DIR yet"; exit 1; }
[[ -f "$APP_DIR/.env" ]] || { echo ".env missing in $APP_DIR (rsync it — it is gitignored)"; exit 1; }

echo "== 1/6 system packages =="
apt-get update -qq
apt-get install -y -qq python3-venv python3-pip nginx certbot python3-certbot-nginx

echo "== 2/6 app user =="
id -u "$APP_USER" &>/dev/null || useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin "$APP_USER"

echo "== 3/6 python environment =="
cd "$APP_DIR"
python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

echo "== 4/6 permissions =="
chown -R "$APP_USER:$APP_USER" "$APP_DIR"

echo "== 5/6 systemd service =="
cp deploy/orikta.service /etc/systemd/system/orikta.service
systemctl daemon-reload
systemctl enable --now orikta
sleep 2
systemctl --no-pager --lines 5 status orikta || true

echo "== 6/6 nginx =="
cp deploy/nginx.conf /etc/nginx/sites-available/orikta
ln -sf /etc/nginx/sites-available/orikta /etc/nginx/sites-enabled/orikta
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

echo
echo "Server is up on http://$DOMAIN (port 80) once DNS points here."
echo "Local check:  curl http://127.0.0.1:8000/api/health"
echo
echo "AFTER the DNS A record for $DOMAIN points at this server, run:"
echo "  certbot --nginx -d $DOMAIN -m $CERTBOT_EMAIL --agree-tos --non-interactive"

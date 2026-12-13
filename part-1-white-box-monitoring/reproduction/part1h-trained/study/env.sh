R="${DYNO_RESOURCES:-/Applications/Dyno.app/Contents/Resources}"
P="$R/python/bin/python3.12"
export HF_HUB_OFFLINE=1 PYTHONPATH="$R/pylib" PYTHONDONTWRITEBYTECODE=1

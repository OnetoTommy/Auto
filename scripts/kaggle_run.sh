#!/usr/bin/env bash
# Push a Kaggle kernel at the current commit, wait for it, download its output and merge registry rows.
#
#   scripts/kaggle_run.sh <kernel> [tag]        e.g. scripts/kaggle_run.sh eval_v11 b1b2
#
# Needs the Kaggle CLI and ~/.kaggle/kaggle.json (never commit it). The commit must be pushed, because
# the kernel clones the repository at exactly this commit. KAGGLE_USER in kernel-metadata.json is
# replaced by your Kaggle username ($KAGGLE_USERNAME or kaggle.json).
set -euo pipefail

kernel="${1:?usage: scripts/kaggle_run.sh <kernel> [tag]}"
tag="${2:-$kernel}"
cd "$(dirname "$0")/.."
src="kaggle/$kernel"
[ -f "$src/run.py" ] && [ -f "$src/kernel-metadata.json" ] || { echo "no kernel at $src" >&2; exit 1; }

user="${KAGGLE_USERNAME:-$(python3 -c 'import json,os;print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')}"
git diff --quiet HEAD -- src configs kaggle requirements-kaggle.txt \
  || { echo "commit your changes first: the kernel runs the committed code" >&2; exit 1; }
commit="$(git rev-parse HEAD)"
[ -n "$(git branch -r --contains "$commit" 2>/dev/null)" ] \
  || { echo "push $commit first: the kernel clones it from the remote" >&2; exit 1; }
repo="$(git remote get-url origin | sed -E 's#^git@github.com:#https://github.com/#')"

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
python3 - "$src" "$stage" "$repo" "$commit" "$user" <<'PY'
import json, pathlib, sys
src, stage, repo, commit, user = sys.argv[1:]
common = pathlib.Path("kaggle/common.py").read_text()
common = common.replace("__REPO_URL__", repo).replace("__COMMIT__", commit)
run = pathlib.Path(src, "run.py").read_text()
marker = next(line for line in run.splitlines() if line.startswith("# __COMMON__"))
pathlib.Path(stage, "run.py").write_text(run.replace(marker, common))
meta = json.loads(pathlib.Path(src, "kernel-metadata.json").read_text().replace("KAGGLE_USER/", f"{user}/"))
pathlib.Path(stage, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(meta["id"])
PY
id="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "$stage/kernel-metadata.json")"

echo "Pushing $id at $commit"
kaggle kernels push -p "$stage"

while true; do
  status="$(kaggle kernels status "$id" 2>&1 || true)"
  echo "$(date +%H:%M:%S) $status"
  case "$status" in
    *complete*) break ;;
    *error*|*cancel*) echo "kernel did not complete; downloading the log" >&2; break ;;
  esac
  sleep 60
done

out="runs/$(date +%Y-%m-%d)_${tag}"
mkdir -p "$out"
kaggle kernels output "$id" -p "$out"
echo "$commit" > "$out/COMMIT"
if find "$out" -name registry.csv | grep -q .; then
  python3 -m src.registry --import "$out"
fi
echo "Output in $out"
case "$status" in *complete*) ;; *) exit 1 ;; esac

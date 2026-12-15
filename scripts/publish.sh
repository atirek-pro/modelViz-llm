#!/usr/bin/env bash
# Publish the private repo's main to the public repo's main as ONE new commit (the public history stays
# separate and clean). Refuses if a private detail is in the files: your git email, your .env drive
# path, or a /Users/<name>/ path.
#
#   make publish MSG="What changed"          (public remote: "public", private: "origin")
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PUBLIC="${PUBLIC_REMOTE:-public}"
MSG="${1:-Update}"
git fetch -q origin main
TREE=$(git rev-parse "origin/main^{tree}")

needles=("$(git config user.email)")
[ -f .env ] && while IFS='=' read -r k v; do
  [ "$k" = MODELS_SSD ] || [ "$k" = MODELS_ROOT ] && [ -n "$v" ] && needles+=("${v%/}")
done < .env
for n in "${needles[@]}"; do
  [ -n "$n" ] && git grep -nIF -e "$n" origin/main -- . && { echo "refusing: a private value is in the files above"; exit 1; }
done
git grep -nIE '/Users/[A-Za-z0-9._-]+/' origin/main -- . ':!scripts/publish.sh' && { echo "refusing: personal /Users/ path above"; exit 1; }

PARENT=()
if git fetch -q "$PUBLIC" main 2>/dev/null; then
  [ "$(git rev-parse "$PUBLIC/main^{tree}")" = "$TREE" ] && { echo "public main is already up to date"; exit 0; }
  PARENT=(-p "$PUBLIC/main")
fi
LOGIN=$(gh api user --jq .login); ID=$(gh api user --jq .id)
EMAIL="${ID}+${LOGIN}@users.noreply.github.com"; NAME=$(git config user.name)
COMMIT=$(GIT_AUTHOR_NAME="$NAME" GIT_AUTHOR_EMAIL="$EMAIL" GIT_COMMITTER_NAME="$NAME" GIT_COMMITTER_EMAIL="$EMAIL" \
         git commit-tree "$TREE" ${PARENT[@]+"${PARENT[@]}"} -m "$MSG")
git push -q "$PUBLIC" "$COMMIT:refs/heads/main"
echo "published $(git rev-parse --short "$COMMIT") to $PUBLIC/main"

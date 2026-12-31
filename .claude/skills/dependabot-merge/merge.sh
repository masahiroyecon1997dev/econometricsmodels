#!/usr/bin/env bash
# Dependabotのpull requestを、指定した順にdevへマージする。
# 使い方: bash .claude/skills/dependabot-merge/merge.sh <PR番号>:<確認した先頭SHA> ...
# devは「ブランチが最新」を必須にしているため、1件ごとにdevを取り込み、CIを待ってマージする。
# 失敗があればその時点で止まる（それより前の分はマージ済みになる）。
set -euo pipefail

TIMEOUT_SECONDS=3600
INTERVAL_SECONDS=30

die() {
  echo "$*" >&2
  exit 1
}

field() { gh pr view "$1" --json "$2" --jq ".$2"; }

# devの必須チェック名のJSON配列
required_checks() {
  gh api "repos/{owner}/{repo}/rules/branches/dev" --jq '[.[]
    | select(.type == "required_status_checks")
    | .parameters.required_status_checks[].context]'
}

# 標準入力の`gh pr view --json statusCheckRollup`を
# {failed: [名前], pending: 件数, passed: 成功した必須チェックの件数}にまとめる。
# 件数は固定しない（必須でないチェックは、付くかどうかが変更内容で変わる）。
# CheckRunはstatus/conclusion/name、StatusContextはstate/contextを持つ。
summarize_checks() {
  jq -c --argjson required "$1" '.statusCheckRollup
    | map({
        name: (.name // .context),
        done: (if .status then .status == "COMPLETED"
               else .state != "PENDING" and .state != "EXPECTED" end),
        result: (.conclusion // .state)
      })
    | {
        failed: [.[] | select(.done and (.result | IN(
          "SUCCESS", "NEUTRAL", "SKIPPED") | not)) | .name],
        pending: [.[] | select(.done | not)] | length,
        passed: [.[] | select(.result == "SUCCESS") | .name
          | select(IN($required[]))] | unique | length
      }'
}

# devより遅れていれば取り込む。取り込み後の先頭SHAを出力する。
update_if_behind() {
  local n=$1 reviewed=$2 behind head parent
  behind=$(gh api "repos/{owner}/{repo}/compare/dev...$(field "$n" headRefName)" \
    --jq .behind_by)
  if [ "$behind" -eq 0 ]; then
    echo "$reviewed"
    return
  fi
  gh pr update-branch "$n" >&2
  for _ in $(seq 60); do
    head=$(field "$n" headRefOid)
    if [ "$head" != "$reviewed" ]; then
      # 新しい先頭は、確認したコミットにdevを取り込んだマージでなければならない
      parent=$(gh api "repos/{owner}/{repo}/commits/$head" --jq '.parents[0].sha')
      [ "$parent" = "$reviewed" ] ||
        die "#$n: 確認後にブランチが変わった。差分を確認し直すこと"
      echo "$head"
      return
    fi
    sleep 5
  done
  die "#$n: update-branchが反映されない"
}

wait_until_mergeable() {
  local n=$1 required=$2 count summary deadline
  count=$(jq length <<<"$required")
  deadline=$((SECONDS + TIMEOUT_SECONDS))
  while [ "$SECONDS" -lt "$deadline" ]; do
    summary=$(gh pr view "$n" --json statusCheckRollup |
      summarize_checks "$required")
    [ "$(jq '.failed | length' <<<"$summary")" -eq 0 ] ||
      die "#$n: 失敗したチェック: $(jq -r '.failed | join(", ")' <<<"$summary")"
    if [ "$(jq .pending <<<"$summary")" -eq 0 ] &&
      [ "$(jq .passed <<<"$summary")" -eq "$count" ] &&
      [ "$(field "$n" mergeStateStatus)" = "CLEAN" ]; then
      return
    fi
    sleep "$INTERVAL_SECONDS"
  done
  die "#$n: 時間切れ（state=$(field "$n" mergeStateStatus), checks=$summary）"
}

main() {
  [ "$#" -gt 0 ] || die "使い方: merge.sh <PR番号>:<確認した先頭SHA> ..."
  cd "$(git rev-parse --show-toplevel)"

  local required arg n reviewed head
  required=$(required_checks)
  [ "$(jq length <<<"$required")" -gt 0 ] || die "devの必須チェックが取得できない"

  # 途中で止まらないよう、全件の前提を先に確かめる
  for arg in "$@"; do
    [[ "$arg" =~ ^[0-9]+:[0-9a-f]{40}$ ]] || die "引数の形式が違う: $arg"
    n=${arg%:*}
    [ "$(gh pr view "$n" --json state,baseRefName,author \
      --jq '"\(.state) \(.baseRefName) \(.author.login)"')" = \
      "OPEN dev app/dependabot" ] ||
      die "#$n: devに向いた未マージのDependabot PRではない"
    [ "$(field "$n" headRefOid)" = "${arg#*:}" ] ||
      die "#$n: 確認後にブランチが変わった。差分を確認し直すこと"
  done

  for arg in "$@"; do
    n=${arg%:*}
    reviewed=${arg#*:}
    head=$(update_if_behind "$n" "$reviewed")
    wait_until_mergeable "$n" "$required"
    gh pr merge "$n" --merge --match-head-commit "$head"
    echo "#$n: merged"
  done
}

# テストで関数だけ読み込めるように、直接実行したときだけ動かす
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi

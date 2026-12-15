#!/usr/bin/env bash
# Checks that run before a release publishes anything. Called by python-publish.yml
# (before the push to main and the PyPI upload) and by release-check.yml (monthly and on demand).
#
# Usage:
#   release_preflight.sh anaconda-token [MIN_DAYS]  needs ANACONDA_API_TOKEN
#   release_preflight.sh version VERSION            format only, no network
#   release_preflight.sh pypi VERSION               PyPI must not have VERSION yet
#   release_preflight.sh tag VERSION                tag vVERSION must not exist; needs GITHUB_REPOSITORY,
#                                                   uses GITHUB_TOKEN if set
#   release_preflight.sh description TEXT           release notes text, see check_description
#
# Each check exits non-zero with an ::error:: line when the release would fail later on.
set -euo pipefail

ANACONDA_API=${ANACONDA_API:-https://api.anaconda.org}
NEW_TOKEN_HELP="Create a new token on anaconda.org (organisation cnapy, Settings, Access) with the scope \
api:write (\"Allow write access to the API site\"; api or all also do), put it into the secret \
ANACONDA_API_TOKEN of the environment build_and_publish and run again."

body=$(mktemp)
trap 'rm -f "$body"' EXIT

# curl prints 000 when it gets no answer at all; timeouts, refused connections and 5xx answers
# are tried again, so that one hiccup of a server does not stop a release
http_get() {
    curl -sS --max-time 30 --retry 3 --retry-delay 3 --retry-connrefused -o "$body" -w '%{http_code}' "$@" || true
}

check_anaconda_token() {
    local min_days=${1:-0}
    if [ -z "${ANACONDA_API_TOKEN:-}" ]; then
        echo "::error::The secret ANACONDA_API_TOKEN is empty or not available to this job. $NEW_TOKEN_HELP"
        return 1
    fi
    # The reads that 'anaconda upload -u cnapy' makes first (/user/cnapy, /package/..., /release/...)
    # are public and succeed with an expired token; only the first write fails. GET /authentication
    # describes the token itself, so it answers 401 for exactly the tokens the upload rejects.
    local code
    code=$(http_get -H "Authorization: token ${ANACONDA_API_TOKEN}" "$ANACONDA_API/authentication")
    case "$code" in
    200) ;;
    401)
        echo "anaconda.org answered: $(head -c 300 "$body")"
        echo "::error::anaconda.org does not accept the token in ANACONDA_API_TOKEN (HTTP 401): it has expired or was revoked. $NEW_TOKEN_HELP"
        return 1
        ;;
    000 | 5*)
        echo "::error::anaconda.org could not be reached (HTTP $code), so the upload would fail as well. Run again later."
        return 1
        ;;
    *)
        # Not a verdict on the token; the upload itself may still work.
        echo "::warning::GET /authentication on anaconda.org answered HTTP $code, so the token could not be checked: $(head -c 300 "$body")"
        return 0
        ;;
    esac
    # Report scopes and expiry. The token value is not part of the answer.
    python3 - "$body" "$min_days" <<'EOF'
import datetime, json, sys

try:
    data = dict(json.load(open(sys.argv[1])))
except (ValueError, TypeError):
    print('anaconda.org accepts the token (no details in its answer)')
    sys.exit(0)
min_days = int(sys.argv[2])
scopes = data.get('scopes')
print(f"anaconda.org accepts the token (name: {data.get('application', '?')}, scopes: {scopes}, expires: {data.get('expires', 'not reported')})")
if isinstance(scopes, list) and not {'all', 'api', 'api:write'} & set(scopes):
    print('::warning::The Anaconda token has none of the scopes all, api, api:write; '
          'the upload to the cnapy channel may be refused.')
expires = data.get('expires')
if expires:
    try:
        when = datetime.datetime.fromisoformat(expires.replace('Z', '+00:00'))
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.timezone.utc)
        days = (when - datetime.datetime.now(datetime.timezone.utc)).days
    except ValueError:
        sys.exit(0)
    if days < min_days:
        print(f'::error::The Anaconda token expires in {days} days ({expires}). Replace it before the next release.')
        sys.exit(1)
    if days < 60:
        print(f'::warning::The Anaconda token expires in {days} days ({expires}).')
EOF
}

check_version() {
    local version=$1
    # Plain release, pre-release, post or dev numbers as PyPI accepts them, without a leading v:
    # the tag gets its v from the workflow.
    if ! [[ $version =~ ^[0-9]+(\.[0-9]+)+((a|b|rc)[0-9]+)?(\.post[0-9]+)?(\.dev[0-9]+)?$ ]]; then
        echo "::error::'$version' is not a version number like 1.21.0 (no leading v, no spaces)."
        return 1
    fi
}

check_description() {
    # python-publish.yml pastes the description into a double-quoted shell argument of
    # 'gh release create', which runs after the PyPI upload. These characters would end
    # the string or be executed there.
    local text=$1
    if [[ $text == *[\"\`\$\\]* ]]; then
        echo "::error::The description contains a double quote, backtick, dollar sign or backslash, which would break the step that creates the GitHub release after the PyPI upload. Leave them out."
        return 1
    fi
}

check_pypi() {
    local version=$1 code
    code=$(http_get "https://pypi.org/pypi/straindesign/${version}/json")
    case "$code" in
    404) echo "PyPI does not have straindesign ${version} yet." ;;
    200)
        echo "::error::PyPI already has straindesign ${version}. A version cannot be uploaded twice: choose the next number."
        return 1
        ;;
    *)
        echo "::error::Could not ask PyPI whether straindesign ${version} exists (HTTP $code). Run again later."
        return 1
        ;;
    esac
}

check_tag() {
    local version=$1 code auth=()
    [ -n "${GITHUB_TOKEN:-}" ] && auth=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
    # A 404 for the tag means something only if the repository itself answers.
    code=$(http_get "${auth[@]}" "https://api.github.com/repos/${GITHUB_REPOSITORY:-}")
    if [ "$code" != 200 ]; then
        echo "::error::Could not read the repository '${GITHUB_REPOSITORY:-}' on GitHub (HTTP $code)."
        return 1
    fi
    code=$(http_get "${auth[@]}" -H "Accept: application/vnd.github+json" \
        "https://api.github.com/repos/${GITHUB_REPOSITORY}/git/ref/tags/v${version}")
    case "$code" in
    404) echo "The tag v${version} does not exist yet." ;;
    200)
        echo "::error::The tag v${version} already exists in ${GITHUB_REPOSITORY}."
        return 1
        ;;
    *)
        echo "::error::Could not ask GitHub whether the tag v${version} exists (HTTP $code)."
        return 1
        ;;
    esac
}

case "${1:-}" in
anaconda-token) check_anaconda_token "${2:-0}" ;;
version) check_version "$2" ;;
description) check_description "${2:-}" ;;
pypi) check_pypi "$2" ;;
tag) check_tag "$2" ;;
*)
    sed -n '2,13p' "$0"
    exit 2
    ;;
esac

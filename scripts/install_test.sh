#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
INSTALL_SH="$SCRIPT_DIR/install.sh"

TMP_ROOT=$(mktemp -d)
trap 'rm -rf "$TMP_ROOT"' EXIT

status() { printf '>>> %s\n' "$*"; }

# Load enable_debian_contrib directly from scripts/install.sh without running main.
eval "$(awk '
    /^enable_debian_contrib\(\) \{/ { in_fn = 1 }
    in_fn { print }
    in_fn && /^\}$/ { exit }
' "$INSTALL_SH")"

fail() {
    printf 'FAIL: %s\n' "$*" >&2
    exit 1
}

assert_file_missing() {
    [ ! -e "$1" ] || fail "expected $1 not to exist, got:\n$(cat "$1")"
}

assert_file_eq() {
    local path="$1"
    local expected="$2"
    local actual
    [ -f "$path" ] || fail "expected $path to exist"
    actual=$(cat "$path")
    if [ "$actual" != "$expected" ]; then
        printf 'FAIL: %s mismatch\n--- expected ---\n%s\n--- actual ---\n%s\n' "$path" "$expected" "$actual" >&2
        exit 1
    fi
}

make_case_dir() {
    mkdir -p "$TMP_ROOT/$1/sources.list.d"
    printf '%s\n' "$TMP_ROOT/$1"
}

SUDO=""
TEMP_DIR="$TMP_ROOT/work"
mkdir -p "$TEMP_DIR"

# Case 1: issue #6923 sources.list where main repos already have contrib and
# only bookworm-security is missing it.
d=$(make_case_dir case1)
cat > "$d/sources.list" <<'EOF'
# Original APT package sources gathered by Ansible
deb http://ftp.fr.debian.org/debian bookworm main contrib non-free non-free-firmware
deb http://ftp.fr.debian.org/debian bookworm-updates main contrib non-free non-free-firmware
deb http://ftp.fr.debian.org/debian bookworm-backports main contrib non-free non-free-firmware

# Debian Security repository
deb http://security.debian.org/debian-security bookworm-security main
EOF
out=$(enable_debian_contrib "$d/sources.list" "$d/sources.list.d")
assert_file_eq "$d/sources.list.d/contrib.list" \
    "deb http://security.debian.org/debian-security bookworm-security contrib"
assert_file_missing "$d/sources.list.d/contrib.sources"
[ "$out" = ">>> Enabling contrib sources..." ] || fail "case1 unexpected status: $out"

# Case 2: all sources already enable contrib -> no file created, no status line.
d=$(make_case_dir case2)
cat > "$d/sources.list" <<'EOF'
deb http://deb.debian.org/debian bookworm main contrib non-free-firmware
deb http://security.debian.org/debian-security bookworm-security main contrib
EOF
cat > "$d/sources.list.d/debian.sources" <<'EOF'
Types: deb deb-src
URIs: http://deb.debian.org/debian
Suites: trixie trixie-updates
Components: main contrib non-free-firmware
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg
EOF
out=$(enable_debian_contrib "$d/sources.list" "$d/sources.list.d")
assert_file_missing "$d/sources.list.d/contrib.list"
assert_file_missing "$d/sources.list.d/contrib.sources"
[ -z "$out" ] || fail "case2 expected no status output, got: $out"

# Case 3: deb822-only system (no /etc/apt/sources.list) with missing contrib,
# non-free-firmware, deb-src, disabled stanzas, comments, and multi-line Signed-By.
d=$(make_case_dir case3)
cat > "$d/sources.list.d/debian.sources" <<'EOF'
Types: deb deb-src
# snapshot comment inside stanza
URIs: http://deb.debian.org/debian
Suites: bookworm bookworm-updates
Components: main non-free-firmware
Signed-By:
 -----BEGIN PGP PUBLIC KEY BLOCK-----
 .
 abcdef
 -----END PGP PUBLIC KEY BLOCK-----

Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm-backports
Components: main
Enabled: no

Types: deb
URIs: http://deb.debian.org/debian-security
Suites: bookworm-security
Components: main contrib
EOF
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_missing "$d/sources.list.d/contrib.list"
assert_file_eq "$d/sources.list.d/contrib.sources" \
'Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm bookworm-updates
Components: contrib
Signed-By:
 -----BEGIN PGP PUBLIC KEY BLOCK-----
 .
 abcdef
 -----END PGP PUBLIC KEY BLOCK-----'

# Case 4: cross-file detection, trailing slash normalization, options, URL
# containing "main", non-exact tokens, inline comments, deb-src, and re-run idempotency.
d=$(make_case_dir "case 4 spaces")
cat > "$d/sources.list" <<'EOF'
# deb http://commented.example/debian bookworm main
deb-src http://deb.debian.org/debian bookworm main contrib
deb [arch=amd64 signed-by=/etc/apt/keyrings/test.gpg] http://main.example.com/debian bookworm main non-free-firmware # contrib
deb http://deb.debian.org/debian/ bookworm main
deb http://deb.debian.org/debian bookworm main-updates
deb http://deb.debian.org/debian stable main contrib-nonfree
EOF
cat > "$d/sources.list.d/existing.list" <<'EOF'
deb http://deb.debian.org/debian bookworm contrib
EOF
cat > "$d/sources.list.d/debian.sources" <<'EOF'
Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm bookworm-updates
Components: main
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg
EOF
cat > "$d/sources.list.d/disabled.sources" <<'EOF'
Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm-updates
Components: main contrib
Enabled: false
EOF
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_eq "$d/sources.list.d/contrib.list" \
'deb [arch=amd64 signed-by=/etc/apt/keyrings/test.gpg] http://main.example.com/debian bookworm contrib
deb http://deb.debian.org/debian stable contrib'
assert_file_eq "$d/sources.list.d/contrib.sources" \
'Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm-updates
Components: contrib
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg'

# Case 5: contrib.list already exists from a prior run with only contrib enabled,
# and is rewritten without self-suppressing.
d=$(make_case_dir case5)
cat > "$d/sources.list" <<'EOF'
deb http://deb.debian.org/debian bookworm main
EOF
cat > "$d/sources.list.d/contrib.list" <<'EOF'
deb http://deb.debian.org/debian bookworm contrib contrib non-free
EOF
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_eq "$d/sources.list.d/contrib.list" \
    "deb http://deb.debian.org/debian bookworm contrib"

# Case 6: multiple deb822 files without trailing blank line do not merge stanzas.
d=$(make_case_dir case6)
printf '%s\n' \
    'Types: deb' \
    'URIs: http://deb.debian.org/debian' \
    'Suites: bookworm' \
    'Components: main' > "$d/sources.list.d/a.sources"
printf '%s\n' \
    'Types: deb' \
    'URIs: http://other.example/debian' \
    'Suites: other' \
    'Components: main contrib' > "$d/sources.list.d/b.sources"
cp "$d/sources.list.d/a.sources" "$d/sources.list.d/debian.sources"
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_eq "$d/sources.list.d/contrib.sources" \
'Types: deb
URIs: http://deb.debian.org/debian
Suites: bookworm
Components: contrib'

# Case 7: multiple URIs in a single deb822 stanza where one URI already has contrib.
d=$(make_case_dir case7)
cat > "$d/sources.list.d/other.list" <<'EOF'
deb http://mirror1.example/debian bookworm contrib
EOF
cat > "$d/sources.list.d/debian.sources" <<'EOF'
Types: deb
URIs: http://mirror1.example/debian http://mirror2.example/debian
Suites: bookworm bookworm-updates
Components: main
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg
EOF
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_eq "$d/sources.list.d/contrib.sources" \
'Types: deb
URIs: http://mirror1.example/debian
Suites: bookworm-updates
Components: contrib
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg

Types: deb
URIs: http://mirror2.example/debian
Suites: bookworm bookworm-updates
Components: contrib
Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg'

# Case 8: missing contrib.sources leaves only contrib.list; deb-src contrib does
# not suppress emitting binary deb contrib.
d=$(make_case_dir case8)
cat > "$d/sources.list" <<'EOF'
deb-src http://deb.debian.org/debian bookworm main contrib
deb http://deb.debian.org/debian bookworm main
EOF
enable_debian_contrib "$d/sources.list" "$d/sources.list.d" > /dev/null
assert_file_eq "$d/sources.list.d/contrib.list" \
    "deb http://deb.debian.org/debian bookworm contrib"
assert_file_missing "$d/sources.list.d/contrib.sources"

echo "PASS: all enable_debian_contrib tests passed"

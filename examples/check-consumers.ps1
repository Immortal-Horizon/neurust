$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$names = 'provider-only','protocol-only','agent-no-providers','agent-no-sqlite','agent-no-workspace','sqlite-no-shell-jobs','mcp-no-providers','complete'
foreach ($name in $names) {
    cargo check --manifest-path (Join-Path $root "consumers/$name/Cargo.toml")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
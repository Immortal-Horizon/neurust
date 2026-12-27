$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
python (Join-Path $root 'check_consumers.py')
exit $LASTEXITCODE

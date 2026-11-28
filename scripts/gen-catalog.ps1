# Generates crates/neurust/src/catalog/snapshot.json from a models.dev style
# catalog. Any models.dev api.json works, as a URL or a local file; this bakes
# a fresh snapshot into the crate, and the runtime can also refresh one.
#
# Usage:
#   pwsh scripts/gen-catalog.ps1 [-Source <path-or-url>] [-Out <path>] [-MaxProviders 80]

param(
    [string]$Source = "https://models.dev/api.json",
    [string]$Out = "crates/neurust/src/catalog/snapshot.json",
    [int]$MaxProviders = 90,
    [switch]$KeepNames
)

# Short keys mirror `neurust::catalog`:
#   id, tools(tl), reasoning(rs), attachment(at), noTemperature(nt), name(nm),
#   limit{ctx,out}, cost{in,out,cacheRead(ca),cacheWrite(cw)}.
$ErrorActionPreference = "Stop"

if (Test-Path -LiteralPath $Source) {
    $catalog = Get-Content -LiteralPath $Source -Raw | ConvertFrom-Json
}
else {
    $catalog = Invoke-RestMethod -Uri $Source
}

# Maps the models.dev `npm` field onto the provider dialects. The models.dev
# `api` field is an endpoint URL, so it becomes `base`.
$apiForNpm = @{
    "@ai-sdk/anthropic"                 = "anthropic"
    "@ai-sdk/google"                    = "google"
    "@ai-sdk/google-vertex"             = "google"
    "@ai-sdk/azure"                     = "azure"
    "@ai-sdk/amazon-bedrock"            = "bedrock"
    "@ai-sdk/openai"                    = "openai"
    "@ai-sdk/openai-compatible"         = "openai-compatible"
    "@openrouter/ai-sdk-provider"       = "openai"
    "@ai-sdk/mistral"                   = "openai-compatible"
    "@ai-sdk/deepseek"                  = "openai-compatible"
    "@ai-sdk/xai"                       = "openai-compatible"
    "@ai-sdk/groq"                      = "openai-compatible"
    "@ai-sdk/togetherai"                = "openai-compatible"
    "@ai-sdk/cohere"                    = "openai-compatible"
    "@ai-sdk/perplexity"                = "openai-compatible"
    "@ai-sdk/cerebras"                  = "openai-compatible"
    "@ai-sdk/fireworks"                 = "openai-compatible"
    "@ai-sdk/ollama"                    = "openai-compatible"
}

function Get-Api($provider) {
    $npm = [string]$provider.npm
    foreach ($key in $apiForNpm.Keys) {
        if ($npm -eq $key) { return $apiForNpm[$key] }
    }
    if ($npm -like "*openai-compatible*") { return "openai-compatible" }
    if ($npm -like "*anthropic*") { return "anthropic" }
    if ($npm -like "*google*") { return "google" }
    if ($npm -like "*openai*") { return "openai" }
    return "openai-compatible"
}

function Get-Base($provider) {
    $api = $null
    if ($provider.PSObject.Properties.Name -contains "api") { $api = [string]$provider.api }
    if ($api -and $api -like "http*") { return $api }
    return $null
}

$providers = @()
foreach ($name in $catalog.PSObject.Properties.Name) {
    $entry = $catalog.$name
    if (-not $entry.models) { continue }
    if ($name -eq "opencode") { continue }

    $api = Get-Api $entry
    $base = Get-Base $entry
    $env = @()
    if ($entry.env) { $env = @($entry.env) }

    $models = @()
    foreach ($modelName in $entry.models.PSObject.Properties.Name) {
        $model = $entry.models.$modelName
        # Dated aliases (claude-sonnet-4-5-20250929) duplicate their base model.
        if ($modelName -match '-\d{8}$' -and $entry.models.PSObject.Properties.Name -contains ($modelName -replace '-\d{8}$', '')) {
            continue
        }
        $obj = [ordered]@{
            id  = [string]$modelName
            tl  = [bool]$model.tool_call
        }
        if ($model.reasoning) { $obj.rs = $true }
        if ($model.attachment) { $obj.at = $true }
        if (-not $model.temperature) { $obj.nt = $true }
        if ($KeepNames -and $model.name) { $obj.nm = [string]$model.name }
        if ($model.limit) {
            $limit = [ordered]@{}
            if ($model.limit.context) { $limit.ctx = [int64]$model.limit.context }
            if ($model.limit.output) { $limit.out = [int64]$model.limit.output }
            if ($limit.Count -gt 0) { $obj.lim = $limit }
        }
        if ($model.cost) {
            $cost = [ordered]@{}
            foreach ($field in @("input", "output", "cache_read", "cache_write")) {
                if ($null -ne $model.cost.$field) {
                    $key = switch ($field) {
                        "input" { "in" }
                        "output" { "out" }
                        "cache_read" { "ca" }
                        "cache_write" { "cw" }
                    }
                    $cost[$key] = [double]$model.cost.$field
                }
            }
            if ($cost.Count -gt 0) { $obj.cost = $cost }
        }
        $models += [pscustomobject]$obj
    }

    if ($models.Count -eq 0) { continue }

    $providerObj = [ordered]@{
        id     = [string]$name
        api    = $api
        models = $models
    }
    if ($entry.name) { $providerObj.nm = [string]$entry.name }
    if ($base) { $providerObj.base = $base }
    if ($env.Count -gt 0) { $providerObj.env = $env }
    $providers += [pscustomobject]$providerObj
}

# Headline providers are always kept; the rest are filled by model count.
$priority = @(
    "anthropic", "openai", "google", "openrouter", "groq", "deepseek", "mistral", "xai",
    "cerebras", "togetherai", "fireworks-ai", "perplexity", "github-copilot", "opencode",
    "ollama", "lmstudio", "vllm", "zai", "zai-coding-plan", "alibaba", "moonshotai", "cohere",
    "amazon-bedrock", "google-vertex", "azure", "llama", "minimax", "kilo", "vercel"
)
$byId = @{}
foreach ($entry in $providers) { $byId[$entry.id] = $entry }
$byPriority = @($priority | Where-Object { $byId.ContainsKey($_) } | ForEach-Object { $byId[$_] })
$byCount = @(
    $providers |
        Where-Object { $priority -notcontains $_.id } |
        Sort-Object -Property @{ Expression = { $_.models.Count } } -Descending
)
$providers = @($byPriority + $byCount)
$trimmed = $false
if ($MaxProviders -gt 0 -and $providers.Count -gt $MaxProviders) {
    $providers = $providers | Select-Object -First $MaxProviders
    $trimmed = $true
}
$providers = $providers | Sort-Object -Property id

$document = [ordered]@{
    generated = (Get-Date -Format "yyyy-MM-dd")
    source    = "models.dev"
    providers = $providers
}

$json = $document | ConvertTo-Json -Depth 12 -Compress
$dir = Split-Path -Parent $Out
if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
Set-Content -LiteralPath $Out -Value $json -NoNewline -Encoding utf8

$size = [math]::Round((Get-Item -LiteralPath $Out).Length / 1KB, 1)
$modelCount = ($providers | ForEach-Object { $_.models.Count } | Measure-Object -Sum).Sum
Write-Output "wrote $Out ($size KB): $($providers.Count) providers, $modelCount models$(if ($trimmed) { ' (trimmed' }) )"

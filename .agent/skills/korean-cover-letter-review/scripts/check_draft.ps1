<#
.SYNOPSIS
Count draft characters (LF, CRLF, non-whitespace) and flag style patterns for manual review.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Draft,

    [int]$Limit = 2500,

    [switch]$BodyOnly
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

if (-not (Test-Path -LiteralPath $Draft)) {
    throw "Draft file not found: $Draft"
}

$raw = [System.IO.File]::ReadAllText((Resolve-Path -LiteralPath $Draft).Path, [System.Text.Encoding]::UTF8)
# Strip UTF-8 BOM if present and normalize line endings to LF
$raw = $raw.TrimStart([char]0xFEFF) -replace "`r`n", "`n" -replace "`r", "`n"

if ($BodyOnly) {
    # Remove YAML frontmatter if present
    if ($raw -match '(?s)^---\n.*?\n---\n*') {
        $raw = $raw -replace '(?s)^---\n.*?\n---\n*', ''
    }
    # Extract text starting after the first question heading (## ...) if present
    $lines = $raw -split "`n"
    $startIdx = 0
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^##\s+') {
            $startIdx = $i + 1
            break
        }
    }
    if ($startIdx -gt 0 -and $startIdx -lt $lines.Count) {
        $bodyLines = $lines[$startIdx..($lines.Count - 1)]
        $s = ($bodyLines -join "`n").Trim("`n")
    } else {
        $s = $raw.Trim("`n")
    }
} else {
    $s = $raw
}

$lfLen = $s.Length
$crlfLen = ($s -replace "`n", "`r`n").Length
$noSpaceLen = ([regex]::Matches($s, '\S')).Count

$counts = [ordered]@{
    'LF 포함'     = $lfLen
    'CRLF 포함'   = $crlfLen
    '모든 공백 제외' = $noSpaceLen
}

foreach ($entry in $counts.GetEnumerator()) {
    $rem = $Limit - $entry.Value
    Write-Host ("{0}: {1:N0}자 / {2:N0}자 (잔여 {3:N0})" -f $entry.Key, $entry.Value, $Limit, $rem)
}

$patterns = [ordered]@{
    '가운뎃점'         = '[\u00b7\u318d\u2027\u30fb\u0387\u2219]'
    '자기방어 후보(문맥 확인)' = '아닙니다|불과합니다|부족하지만|비록|못했지만|경험이 부족'
    '상투어 후보(문맥 확인)'  = '첫째|둘째|셋째|극대화|견인|혁신적인|도모하|끊임없이 성장|체득했|역량을 접목'
}

$splitLines = $s -split "`n"
foreach ($entry in $patterns.GetEnumerator()) {
    $matchesList = New-Object System.Collections.Generic.List[string]
    for ($i = 0; $i -lt $splitLines.Count; $i++) {
        $ms = [regex]::Matches($splitLines[$i], $entry.Value)
        foreach ($m in $ms) {
            $matchesList.Add("($($i + 1), '$($m.Value)')")
        }
    }
    if ($matchesList.Count -gt 0) {
        Write-Host ("{0}: {1}건 [{2}]" -f $entry.Key, $matchesList.Count, ($matchesList -join ', '))
    } else {
        Write-Host ("{0}: 0건" -f $entry.Key)
    }
}

$verdict = if ($crlfLen -le $Limit) { '제한 이내(LF 및 CRLF)' } else { '분량 조정 필요(CRLF 기준)' }
Write-Host ("판정: {0}" -f $verdict)

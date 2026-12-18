<#
.SYNOPSIS
Count draft characters (LF, CRLF, non-whitespace) and flag style patterns for manual review.
Supports plain-text drafts as well as single- or multi-question Obsidian markdown files via -BodyOnly.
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

function Invoke-DraftReport {
    param(
        [string]$Text,
        [int]$CharLimit,
        [string]$Label = ''
    )

    if ($Label) {
        Write-Host "=== $Label ==="
    }

    $lfLen = $Text.Length
    $crlfLen = ($Text -replace "`n", "`r`n").Length
    $noSpaceLen = ([regex]::Matches($Text, '\S')).Count

    $counts = [ordered]@{
        'LF 포함'     = $lfLen
        'CRLF 포함'   = $crlfLen
        '모든 공백 제외' = $noSpaceLen
    }

    foreach ($entry in $counts.GetEnumerator()) {
        $rem = $CharLimit - $entry.Value
        Write-Host ("{0}: {1:N0}자 / {2:N0}자 (잔여 {3:N0})" -f $entry.Key, $entry.Value, $CharLimit, $rem)
    }

    $patterns = [ordered]@{
        '가운뎃점'         = '[\u00b7\u318d\u2027\u30fb\u0387\u2219]'
        '자기방어 후보(문맥 확인)' = '아닙니다|불과합니다|부족하지만|비록|못했지만|경험이 부족'
        '상투어 후보(문맥 확인)'  = '첫째|둘째|셋째|극대화|견인|혁신적인|도모하|끊임없이 성장|체득했|역량을 접목'
    }

    $splitLines = $Text -split "`n"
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

    $verdict = if ($crlfLen -le $CharLimit) { '제한 이내(LF 및 CRLF)' } else { '분량 조정 필요(CRLF 기준)' }
    Write-Host ("판정: {0}" -f $verdict)
}

$raw = [System.IO.File]::ReadAllText((Resolve-Path -LiteralPath $Draft).Path, [System.Text.Encoding]::UTF8)
$raw = $raw.TrimStart([char]0xFEFF) -replace "`r`n", "`n" -replace "`r", "`n"

if ($BodyOnly) {
    if ($raw -match '(?s)^---\n.*?\n---\n*') {
        $raw = $raw -replace '(?s)^---\n.*?\n---\n*', ''
    }

    $lines = $raw -split "`n"
    $headingIndices = New-Object System.Collections.Generic.List[int]
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^##\s+') {
            $headingIndices.Add($i)
        }
    }

    if ($headingIndices.Count -eq 1) {
        $startIdx = $headingIndices[0] + 1
        $body = if ($startIdx -lt $lines.Count) { ($lines[$startIdx..($lines.Count - 1)] -join "`n").Trim("`n") } else { '' }
        Invoke-DraftReport -Text $body -CharLimit $Limit
    } elseif ($headingIndices.Count -gt 1) {
        for ($h = 0; $h -lt $headingIndices.Count; $h++) {
            $headIdx = $headingIndices[$h]
            $startIdx = $headIdx + 1
            $endIdx = if ($h + 1 -lt $headingIndices.Count) { $headingIndices[$h + 1] - 1 } else { $lines.Count - 1 }
            $title = ($lines[$headIdx] -replace '^##\s+', '').Trim()
            $sectionLimit = $Limit
            if ($title -match '([0-9][0-9,]*)\s*자') {
                $parsed = [int]($Matches[1] -replace ',', '')
                if ($parsed -gt 0) { $sectionLimit = $parsed }
            }
            $body = if ($startIdx -le $endIdx) { ($lines[$startIdx..$endIdx] -join "`n").Trim("`n") } else { '' }
            Invoke-DraftReport -Text $body -CharLimit $sectionLimit -Label $title
            if ($h + 1 -lt $headingIndices.Count) { Write-Host '' }
        }
    } else {
        Invoke-DraftReport -Text ($raw.Trim("`n")) -CharLimit $Limit
    }
} else {
    Invoke-DraftReport -Text $raw -CharLimit $Limit
}

# SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $Executable,
    [Parameter(Mandatory = $true)] [string] $Nro,
    [Parameter(Mandatory = $true)] [string] $OutputDirectory,
    [ValidateRange(1, 20)] [int] $Runs = 3,
    [ValidateRange(60, 3600)] [int] $TimeoutSeconds = 900,
    [ValidateSet('Game', 'Pace')] [string] $Workload = 'Game',
    [switch] $Profile
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Profile -and $Workload -ne 'Game') {
    throw 'Profiling is supported only for the Game workload.'
}

function Get-IniValue {
    param([string[]] $Lines, [string] $Section, [string] $Key)

    $currentSection = ''
    foreach ($line in $Lines) {
        if ($line -match '^\[(.+)\]$') {
            $currentSection = $Matches[1]
        } elseif ($currentSection -eq $Section -and
                  $line.StartsWith("$Key=", [StringComparison]::Ordinal)) {
            return $line.Substring($Key.Length + 1)
        }
    }
    return ''
}

function Get-ReplaySettings {
    param([string[]] $Lines)

    return [ordered]@{
        use_speed_limit = Get-IniValue $Lines 'Core' 'use_speed_limit'
        speed_limit = Get-IniValue $Lines 'Core' 'speed_limit'
        backend = Get-IniValue $Lines 'Renderer' 'backend'
        debug = Get-IniValue $Lines 'Renderer' 'debug'
        vulkan_device = Get-IniValue $Lines 'Renderer' 'vulkan_device'
        gpu_accuracy = Get-IniValue $Lines 'Renderer' 'gpu_accuracy'
        resolution_setup = Get-IniValue $Lines 'Renderer' 'resolution_setup'
        use_vsync = Get-IniValue $Lines 'Renderer' 'use_vsync'
        frame_gen = Get-IniValue $Lines 'Renderer' 'frame_gen'
        use_asynchronous_shaders = Get-IniValue $Lines 'Renderer' 'use_asynchronous_shaders'
        fast_gpu_time = Get-IniValue $Lines 'System' 'fast_gpu_time'
    }
}

function Get-PortableStorage {
    param([string[]] $Lines, [string] $UserDirectory)

    $paths = [ordered]@{}
    foreach ($name in @('nand', 'sdmc', 'load', 'dump', 'tas')) {
        $key = "${name}_directory"
        $configured = Get-IniValue $Lines 'Data%20Storage' $key
        if ($configured) {
            $actual = [IO.Path]::GetFullPath($configured.Replace('/', '\'))
            $expected = [IO.Path]::GetFullPath((Join-Path $UserDirectory $name))
            if (-not [StringComparer]::OrdinalIgnoreCase.Equals($actual.TrimEnd('\'),
                                                               $expected.TrimEnd('\'))) {
                throw "The configured $key is $actual, not $expected. Use an isolated portable configuration."
            }
        }
        $paths[$key] = $configured
    }
    $save = Get-IniValue $Lines 'Data%20Storage' 'save_directory'
    if ($save) {
        $actual = [IO.Path]::GetFullPath($save.Replace('/', '\'))
        $root = [IO.Path]::GetFullPath($UserDirectory).TrimEnd('\')
        if (-not ([StringComparer]::OrdinalIgnoreCase.Equals($actual, $root) -or
                  $actual.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase))) {
            throw "The configured save_directory is $actual, outside $root. Use an isolated portable configuration."
        }
    }
    $paths.save_directory = $save
    return $paths
}

$exePath = (Resolve-Path -LiteralPath $Executable).ProviderPath
$nroPath = (Resolve-Path -LiteralPath $Nro).ProviderPath
$portable = Split-Path -Parent $exePath
$user = Join-Path $portable 'user'
$configPath = Join-Path $user 'config\qt-config.ini'
$logPath = Join-Path $user 'log\eden_log.txt'
$sdmc = Join-Path $user 'sdmc'
$modePath = Join-Path $sdmc 'amberlith\mode'

if (-not (Test-Path -LiteralPath $configPath -PathType Leaf) -or
    -not (Test-Path -LiteralPath $modePath -PathType Leaf)) {
    throw 'The executable must be in a portable Eden directory with user/config/qt-config.ini and user/sdmc/amberlith/mode.'
}

$configLines = @(Get-Content -LiteralPath $configPath)
$storage = Get-PortableStorage $configLines $user
$storageJson = $storage | ConvertTo-Json -Compress

$mode = (Get-Content -LiteralPath $modePath -Raw).Trim()
if ($Workload -eq 'Game') {
    if ($mode -notmatch '(^|\s)quick(\s|$)' -or $mode -notmatch '(^|\s)game(\s|$)' -or
        $mode -notmatch '(^|\s)level=3(\s|$)' -or $mode -notmatch '(^|\s)frames=120(\s|$)') {
        throw 'The mode must be a quick game run with level=3 and frames=120.'
    }
} elseif ($mode -cne 'quick pace machine=eden') {
    throw 'The pace workload requires exactly: quick pace machine=eden.'
}

$settings = Get-ReplaySettings $configLines
$settingsJson = $settings | ConvertTo-Json -Compress

$outputPath = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $outputPath) {
    throw "Output directory already exists: $outputPath"
}
New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
$manifestPath = Join-Path $outputPath 'manifest.json'
$manifest = [ordered]@{
    requested_runs = $Runs
    status = 'running'
    error = $null
    executable = $exePath
    executable_sha256 = (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash
    nro = $nroPath
    nro_sha256 = (Get-FileHash -LiteralPath $nroPath -Algorithm SHA256).Hash
    workload = $Workload
    profiled = [bool]$Profile
    mode = $mode
    settings = $settings
    storage_paths = $storage
    runs = @()
}
$manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

$firstFailures = $null
try {
for ($i = 1; $i -le $Runs; ++$i) {
    $currentConfig = @(Get-Content -LiteralPath $configPath)
    if ((Get-Content -LiteralPath $modePath -Raw).Trim() -cne $mode -or
        ((Get-ReplaySettings $currentConfig | ConvertTo-Json -Compress) -cne $settingsJson) -or
        ((Get-PortableStorage $currentConfig $user | ConvertTo-Json -Compress) -cne $storageJson)) {
        throw 'The replay mode, renderer settings or portable storage paths changed between runs.'
    }
    if ((Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash -ne $manifest.executable_sha256 -or
        (Get-FileHash -LiteralPath $nroPath -Algorithm SHA256).Hash -ne $manifest.nro_sha256) {
        throw 'The executable or NRO changed between runs.'
    }

    $otherProcesses = @(Get-Process -Name 'eden*' -ErrorAction SilentlyContinue |
        Where-Object {
            # An unreadable path cannot be ruled out as sharing this portable profile.
            if (-not $_.Path) { throw "Cannot inspect an existing Eden process (PID $($_.Id))." }
            [StringComparer]::OrdinalIgnoreCase.Equals(
                [IO.Path]::GetDirectoryName($_.Path), $portable)
        })
    if ($otherProcesses.Count -ne 0) {
        throw "Another Eden process is using $portable. Run the replay alone."
    }

    if (Test-Path -LiteralPath $logPath -PathType Leaf) {
        Move-Item -LiteralPath $logPath -Destination (Join-Path $outputPath ('previous-{0:D2}.log' -f $i))
    }

    $profilePath = Join-Path $outputPath ('run-{0:D2}-profile.json' -f $i)
    $arguments = if ($Profile) {
        '--profile-output "{0}" "{1}"' -f $profilePath, $nroPath
    } else {
        '"{0}"' -f $nroPath
    }
    $process = Start-Process -FilePath $exePath -ArgumentList $arguments -WorkingDirectory $portable -PassThru -WindowStyle Hidden
    try {
        $finished = $process.WaitForExit($TimeoutSeconds * 1000)
    } finally {
        if (-not $process.HasExited) {
            Stop-Process -Id $process.Id
            $process.WaitForExit()
        }
    }

    $savedLog = Join-Path $outputPath ('run-{0:D2}.log' -f $i)
    if (-not (Test-Path -LiteralPath $logPath -PathType Leaf)) {
        throw "Run $i did not write a fresh Eden log."
    }
    Copy-Item -LiteralPath $logPath -Destination $savedLog
    $profileError = $null
    $profileHash = $null
    if ($Profile) {
        try {
            if (-not (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
                throw "Profile file missing: $profilePath"
            }
            $profileData = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json -ErrorAction Stop
            if ($null -eq $profileData.metrics) { throw 'Profile has no metrics object.' }
            $profileHash = (Get-FileHash -LiteralPath $profilePath -Algorithm SHA256).Hash
        } catch {
            $profileError = $_.Exception.Message
        }
    }

    $malformedRecords = @()
    $lineNumber = 0
    $records = @(foreach ($line in Get-Content -LiteralPath $savedLog) {
        ++$lineNumber
        $marker = 'OutputDebugString: {'
        $offset = $line.IndexOf($marker, [StringComparison]::Ordinal)
        if ($offset -ge 0) {
            try {
                $line.Substring($offset + 'OutputDebugString: '.Length) | ConvertFrom-Json -ErrorAction Stop
            } catch {
                $malformedRecords += [ordered]@{
                    line = $lineNumber
                    error = $_.Exception.Message
                }
            }
        }
    })
    $summary = $records | Where-Object type -eq 'summary' | Select-Object -Last 1
    $cases = @($records | Where-Object type -eq 'case')
    $frames = $null
    $judged = @()
    $judgedValid = $false
    $failures = @($cases | Where-Object result -eq 'fail' |
        ForEach-Object { [ordered]@{ suite = $_.suite; name = $_.name; detail = $_.detail } })
    $failureSignature = (@($failures | ForEach-Object { "$($_.suite)`t$($_.name)`t$($_.detail)" }) -join "`n")
    $timings = [ordered]@{}
    $paceCases = @()
    $paceValid = $false
    if ($Workload -eq 'Game') {
        $frames = $cases | Where-Object { $_.suite -eq 'wimsy' -and $_.name -eq 'level 3: 120 frames are drawn and presented' } | Select-Object -Last 1
        $judged = @($cases | Where-Object { $_.suite -eq 'wimsy' -and $_.name -match '^level 3, frame \d+ of 120 is what the processor works out$' } |
            ForEach-Object { [ordered]@{ name = $_.name; result = $_.result; detail = $_.detail } })
        $expectedFrames = @(0, 29, 59, 89, 119 | ForEach-Object {
            "level 3, frame $_ of 120 is what the processor works out"
        })
        $judgedValid = $judged.Count -eq $expectedFrames.Count
        for ($j = 0; $judgedValid -and $j -lt $expectedFrames.Count; ++$j) {
            $judgedValid = $judged[$j].name -eq $expectedFrames[$j] -and
                $judged[$j].result -in @('pass', 'fail')
        }
        foreach ($case in $cases) {
            if ($case.suite -eq 'wimsy' -and $case.name -like 'level 3, 120 frames,*' -and
                $null -ne $case.PSObject.Properties['us']) {
                $timings[$case.name] = $case.us
            }
        }
    } else {
        $expectedPaceSuites = [ordered]@{
            'pace-cpu' = 10; 'pace-code' = 16; 'pace-mem' = 4; 'pace-thread' = 5
            'pace-timer' = 7; 'pace-fs' = 4; 'pace-gpu' = 6
        }
        $untimedPaceCases = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        @(
            'pace-cpu: a thread starts on each of the three cores'
            'pace-thread: a thread starts on each of the three cores'
            'pace-fs: the memory card opens as a file system'
            'pace-gpu: graphics device opens with a 1024 by 1024 target'
            'pace-gpu: the flat shaders load'
        ) | ForEach-Object { [void]$untimedPaceCases.Add($_) }
        $seenPaceCases = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        $paceCases = @($cases | Where-Object { $_.suite -clike 'pace-*' })
        $paceValid = $paceCases.Count -eq 52
        foreach ($suite in $expectedPaceSuites.Keys) {
            $paceValid = $paceValid -and @($paceCases | Where-Object { $_.suite -ceq $suite }).Count -eq $expectedPaceSuites[$suite]
        }
        foreach ($case in $paceCases) {
            $key = "$($case.suite): $($case.name)"
            $rawTime = $case.PSObject.Properties['us']
            if ($case.result -cne 'pass' -or -not $seenPaceCases.Add($key)) {
                $paceValid = $false
            } elseif ($untimedPaceCases.Contains($key)) {
                if ($null -ne $rawTime) { $paceValid = $false }
            } elseif ($null -eq $rawTime -or
                    ($rawTime.Value -isnot [int] -and $rawTime.Value -isnot [long]) -or
                    $rawTime.Value -le 0) {
                $paceValid = $false
            } else {
                $timings[$key] = $rawTime.Value
            }
        }
        $paceValid = $paceValid -and $timings.Count -eq 47
    }
    $renderMean = "level 3, 120 frames, the render thread's part, the graphics unit's in it: the mean"
    $hashesUnchanged = (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash -eq $manifest.executable_sha256 -and
        (Get-FileHash -LiteralPath $nroPath -Algorithm SHA256).Hash -eq $manifest.nro_sha256
    $modeUnchanged = $false
    $settingsUnchanged = $false
    $sdmcUnchanged = $false
    $storageUnchanged = $false
    $postRunSettingsError = $null
    try {
        $modeUnchanged = (Get-Content -LiteralPath $modePath -Raw).Trim() -ceq $mode
        $postRunConfig = @(Get-Content -LiteralPath $configPath)
        $settingsUnchanged = ((Get-ReplaySettings $postRunConfig |
            ConvertTo-Json -Compress) -ceq $settingsJson)
        $postRunStorage = Get-PortableStorage $postRunConfig $user
        $sdmcUnchanged = $postRunStorage.sdmc_directory -ceq $storage.sdmc_directory
        $storageUnchanged = ($postRunStorage | ConvertTo-Json -Compress) -ceq $storageJson
    } catch {
        $postRunSettingsError = $_.Exception.Message
    }

    $valid = $finished -and $process.ExitCode -eq 0 -and $malformedRecords.Count -eq 0 -and
        $null -ne $summary -and
        $summary.crashed -eq 0 -and ($Workload -ne 'Pace' -or $summary.failed -eq 0) -and
        (($Workload -eq 'Game' -and $null -ne $frames -and $frames.result -eq 'pass' -and
          $judgedValid -and $timings.Contains($renderMean)) -or
         ($Workload -eq 'Pace' -and $paceValid)) -and $hashesUnchanged -and
        $null -eq $profileError -and $modeUnchanged -and $settingsUnchanged -and
        $sdmcUnchanged -and $storageUnchanged
    $result = [ordered]@{
        index = $i
        status = if ($valid) { 'complete' } else { 'failed' }
        exit_code = $process.ExitCode
        timed_out = -not $finished
        malformed_records = $malformedRecords
        mode_unchanged = $modeUnchanged
        settings_unchanged = $settingsUnchanged
        sdmc_unchanged = $sdmcUnchanged
        storage_unchanged = $storageUnchanged
        post_run_settings_error = $postRunSettingsError
        log = Split-Path -Leaf $savedLog
        profile = if ($profileHash) { Split-Path -Leaf $profilePath } else { $null }
        profile_sha256 = $profileHash
        profile_error = $profileError
        summary = $summary
        frames = $frames
        judged = $judged
        pace_case_count = $paceCases.Count
        pace_timed_count = if ($Workload -eq 'Pace') { $timings.Count } else { 0 }
        pace_cases = @($paceCases | ForEach-Object {
            $rawTime = $_.PSObject.Properties['us']
            [ordered]@{ suite = $_.suite; name = $_.name; raw_us = if ($rawTime) { $rawTime.Value } else { $null }; detail = $_.detail; result = $_.result }
        })
        failures = $failures
        timings_us = if ($Workload -eq 'Game') { $timings } else { [ordered]@{} }
    }
    $manifest.runs += $result
    $manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

    if ($postRunSettingsError) {
        throw "Run $i could not verify its final settings: $postRunSettingsError"
    }
    if (-not $modeUnchanged -or -not $settingsUnchanged -or -not $storageUnchanged) {
        throw "Run $i changed the replay mode, renderer settings or portable storage paths; inspect $modePath and $configPath."
    }
    if (-not $valid) {
        throw "Run $i did not complete the $Workload workload; inspect $savedLog."
    }
    if ($null -ne $firstFailures -and $failureSignature -ne $firstFailures) {
        throw "Run $i has different failed cases from run 1; inspect $manifestPath."
    }
    $firstFailures = $failureSignature
    if ($Workload -eq 'Game') {
        Write-Host ("Run {0}: {1} passed, {2} failed, {3} skipped; render mean {4} us" -f
            $i, $summary.passed, $summary.failed, $summary.skipped, $timings[$renderMean])
    } else {
        Write-Host ("Run {0}: {1} passed, {2} failed, {3} skipped; 47 of 52 pace cases timed" -f
            $i, $summary.passed, $summary.failed, $summary.skipped)
    }
}
$manifest.status = 'complete'
$manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
} catch {
    $manifest.status = 'failed'
    $manifest.error = $_.Exception.Message
    $manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    throw
}

if ($manifest.runs[0].summary.failed -gt 0) {
    Write-Warning "Amberlith reported $($manifest.runs[0].summary.failed) failed cases in every run; inspect the manifest before accepting a change."
}
Write-Host "Replay saved to $manifestPath"

#requires -Version 7.0
[CmdletBinding()]
param(
    [string]$DataRoot = (Join-Path ([Environment]::GetFolderPath('LocalApplicationData', 'DoNotVerify')) 'Strata/Launcher'),
    [string]$Runner,
    [string]$CacheRoot,
    [string]$Plan,
    [ValidateSet('Automatic', 'Balanced', 'Memory Light', 'Max FPS')]
    [string]$Preset = 'Automatic',
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'launcher-runtime.ps1')
$dataRoot = [IO.Path]::GetFullPath($DataRoot)
if ($dataRoot -eq $repo -or $dataRoot.StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a launcher data folder outside the Strata checkout.'
}
$cacheRoot = if ($CacheRoot) { [IO.Path]::GetFullPath($CacheRoot) } else { Join-Path $dataRoot 'cache' }
$libraryFile = Join-Path $dataRoot 'titles.json'
$titleRoot = Join-Path $dataRoot 'titles'
$entries = [Collections.Generic.List[object]]::new()
$libraryRecovery = $null
function Read-LauncherLibrary([string]$path) {
    $items = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json -AsHashtable -NoEnumerate
    if ($items -isnot [array]) { throw 'The launcher library must be a JSON array.' }
    foreach ($entry in $items) {
        if ($entry -isnot [Collections.IDictionary] -or $entry.exe -isnot [string] -or
            -not [IO.Path]::IsPathFullyQualified($entry.exe) -or $entry.name -isnot [string] -or
            [string]::IsNullOrWhiteSpace($entry.name)) {
            throw 'The launcher library contains an invalid title entry.'
        }
        $entry
    }
}

if ([IO.File]::Exists($libraryFile)) {
    try {
        foreach ($entry in (Read-LauncherLibrary $libraryFile)) { $entries.Add($entry) }
    } catch {
        $entries.Clear()
        if (-not [IO.File]::Exists("$libraryFile.bak")) {
            throw "Unable to read the launcher library at '$libraryFile'. $($_.Exception.Message)"
        }
        foreach ($entry in (Read-LauncherLibrary "$libraryFile.bak")) { $entries.Add($entry) }
        $libraryRecovery = 'Recovered the title list from its previous settings backup.'
    }
}

if (-not $Runner) {
    $binaryName = if ($IsWindows) { 'strata-cli.exe' } else { 'strata-cli' }
    $candidates = @((Join-Path $repo $binaryName)) +
        @('diag', 'release', 'debug').ForEach({ Join-Path $repo "target/$_/$binaryName" })
    $Runner = $candidates | Where-Object { [IO.File]::Exists($_) } | Select-Object -First 1
} else {
    $Runner = [IO.Path]::GetFullPath($Runner)
}

function Get-LauncherPreflight([string]$executable) {
    $volume = [IO.Path]::GetPathRoot($dataRoot)
    $available = try { [IO.DriveInfo]::new($volume).AvailableFreeSpace } catch { $null }
    $os = try { Get-CimInstance Win32_OperatingSystem -ErrorAction Stop } catch { $null }
    $totalRamBytes = if ($os) { [int64]$os.TotalVisibleMemorySize * 1024 } else { $null }
    $freeCommitBytes = if ($os) { [int64]$os.FreeVirtualMemory * 1024 } else { $null }
    $vramBytes = try {
        (Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -Name HardwareInformation.qwMemorySize -ErrorAction SilentlyContinue |
            Measure-Object -Property 'HardwareInformation.qwMemorySize' -Maximum).Maximum
    } catch { $null }
    $smartAppControl = try {
        (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' -Name VerifiedAndReputablePolicyState -ErrorAction Stop).VerifiedAndReputablePolicyState
    } catch { $null }
    [pscustomobject]@{
        Titles = $entries.Count
        Runner = $executable
        RunnerExists = [bool]($executable -and (Test-Path -LiteralPath $executable -PathType Leaf))
        DataRoot = $dataRoot
        CacheRoot = $cacheRoot
        LibraryRecovery = $libraryRecovery
        DataVolumeAvailableBytes = $available
        TotalRamBytes = $totalRamBytes
        FreeCommitBytes = $freeCommitBytes
        DedicatedVramBytes = $vramBytes
        SmartAppControlState = $smartAppControl
        Presets = @('Balanced', 'Memory Light', 'Max FPS')
        OSArchitecture = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    }
}

if ($Plan) {
    $titleSettings = Get-Content -LiteralPath $Plan -Raw | ConvertFrom-Json -AsHashtable
    if ($titleSettings -isnot [Collections.IDictionary]) { throw 'A launch profile must be a JSON object.' }
    $hardware = Get-LauncherPreflight $Runner
    New-StrataLaunchPlan $titleSettings $Runner $titleRoot $cacheRoot $Preset $hardware.DedicatedVramBytes $hardware.TotalRamBytes |
        ConvertTo-Json -Depth 5
    return
}

if ($Check) {
    Get-LauncherPreflight $Runner
    return
}

if (-not $IsWindows) { throw 'The graphical launcher requires Windows. Use the native Linux launcher or the -Check and -Plan options.' }
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()

function Save-Library {
    [void][IO.Directory]::CreateDirectory($dataRoot)
    $temporary = "$libraryFile.$PID.$([Guid]::NewGuid().ToString('N')).tmp"
    try {
        [IO.File]::WriteAllText($temporary, (ConvertTo-Json -InputObject @($entries.ToArray()) -Depth 4))
        if ([IO.File]::Exists($libraryFile) -and -not $libraryRecovery) {
            [IO.File]::Replace($temporary, $libraryFile, "$libraryFile.bak")
        } else {
            [IO.File]::Move($temporary, $libraryFile, $true)
            $script:libraryRecovery = $null
        }
    } finally {
        if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) }
    }
}

function Select-Executable([string]$title) {
    $dialog = [Windows.Forms.OpenFileDialog]::new()
    try {
        $dialog.Title = $title
        $dialog.Filter = 'Executables (*.exe)|*.exe'
        $dialog.CheckFileExists = $true
        if ($dialog.ShowDialog($form) -eq 'OK') { $dialog.FileName }
    } finally { $dialog.Dispose() }
}

function Open-Folder([string]$folder) {
    [void][IO.Directory]::CreateDirectory($folder)
    $shell = [Diagnostics.ProcessStartInfo]::new($folder)
    $shell.UseShellExecute = $true
    [void][Diagnostics.Process]::Start($shell)
}

function New-Button([string]$text, [bool]$primary = $false) {
    $button = [Windows.Forms.Button]::new()
    $button.Text = $text
    $button.AutoSize = $true
    $button.Height = 34
    $button.FlatStyle = 'Flat'
    $button.FlatAppearance.BorderColor = $border
    $button.BackColor = if ($primary) { $accent } else { $panel }
    $button.ForeColor = if ($primary) { $ink } else { $foreground }
    $button.Padding = [Windows.Forms.Padding]::new(8, 1, 8, 1)
    $button
}

function Add-Setting([int]$row, [string]$label, [Windows.Forms.Control]$inputControl) {
    $caption = [Windows.Forms.Label]::new()
    $caption.Text = $label
    $caption.TextAlign = 'MiddleLeft'
    $caption.Dock = 'Fill'
    $settings.Controls.Add($caption, 0, $row)
    $inputControl.Dock = 'Fill'
    $inputControl.BackColor = $panel
    $inputControl.ForeColor = $foreground
    $inputControl.Margin = [Windows.Forms.Padding]::new(3, 4, 3, 4)
    $settings.Controls.Add($inputControl, 1, $row)
}

$ink = [Drawing.Color]::FromArgb(16, 19, 28)
$panel = [Drawing.Color]::FromArgb(29, 34, 46)
$border = [Drawing.Color]::FromArgb(65, 74, 91)
$accent = [Drawing.Color]::FromArgb(161, 225, 196)
$foreground = [Drawing.Color]::FromArgb(235, 239, 245)
$form = [Windows.Forms.Form]::new()
$form.Text = 'Strata Launcher'
$form.Size = [Drawing.Size]::new(1000, 680)
$form.MinimumSize = [Drawing.Size]::new(820, 580)
$form.StartPosition = 'CenterScreen'
$form.AutoScaleMode = 'Dpi'
$form.AutoScroll = $true
$form.BackColor = $ink
$form.ForeColor = $foreground
$form.Font = [Drawing.Font]::new('Segoe UI', 10)

$layout = [Windows.Forms.TableLayoutPanel]::new()
$layout.Dock = 'Fill'
$layout.AutoScroll = $true
$layout.Padding = [Windows.Forms.Padding]::new(20)
$layout.ColumnCount = 1
$layout.RowCount = 3
[void]$layout.RowStyles.Add([Windows.Forms.RowStyle]::new('Absolute', 66))
[void]$layout.RowStyles.Add([Windows.Forms.RowStyle]::new('Percent', 100))
[void]$layout.RowStyles.Add([Windows.Forms.RowStyle]::new('Absolute', 32))
$form.Controls.Add($layout)

$heading = [Windows.Forms.Label]::new()
$heading.Text = 'Strata'
$heading.Font = [Drawing.Font]::new('Segoe UI', [single]26, [Drawing.FontStyle]::Bold)
$heading.Dock = 'Fill'
$layout.Controls.Add($heading, 0, 0)

$workspace = [Windows.Forms.TableLayoutPanel]::new()
$workspace.Dock = 'Fill'
$workspace.ColumnCount = 2
$workspace.RowCount = 2
[void]$workspace.ColumnStyles.Add([Windows.Forms.ColumnStyle]::new('Percent', 32))
[void]$workspace.ColumnStyles.Add([Windows.Forms.ColumnStyle]::new('Percent', 68))
[void]$workspace.RowStyles.Add([Windows.Forms.RowStyle]::new('Absolute', 46))
[void]$workspace.RowStyles.Add([Windows.Forms.RowStyle]::new('Percent', 100))
$layout.Controls.Add($workspace, 0, 1)

$libraryActions = [Windows.Forms.FlowLayoutPanel]::new()
$libraryActions.Dock = 'Fill'
$add = New-Button 'Add title' $true
$remove = New-Button 'Remove'
$profiles = New-Button 'Profiles'
$profileMenu = [Windows.Forms.ContextMenuStrip]::new()
$importProfile = $profileMenu.Items.Add('Import profile')
$exportProfile = $profileMenu.Items.Add('Export selected profile')
$profiles.add_Click({ $profileMenu.Show($profiles, 0, $profiles.Height) })
$libraryActions.Controls.AddRange(@($add, $remove, $profiles))
$workspace.Controls.Add($libraryActions, 0, 0)
$library = [Windows.Forms.ListBox]::new()
$library.AccessibleName = 'Title library'
$library.Dock = 'Fill'
$library.BackColor = $panel
$library.ForeColor = $foreground
$library.Margin = [Windows.Forms.Padding]::new(3, 3, 12, 3)
$workspace.Controls.Add($library, 0, 1)

$actions = [Windows.Forms.FlowLayoutPanel]::new()
$actions.Dock = 'Fill'
$actions.AutoScroll = $true
$actions.WrapContents = $false
$launch = New-Button 'Play' $true
$save = New-Button 'Save settings'
$saves = New-Button 'Open saves'
$warm = New-Button 'Warm cache'
$cancel = New-Button 'Cancel'
$cancel.AccessibleName = 'Cancel current runner operation'
$probe = New-Button 'Hardware report'
$updates = New-Button 'Releases'
$actions.Controls.AddRange(@($launch, $save, $saves, $probe, $warm, $cancel, $updates))
$workspace.Controls.Add($actions, 1, 0)

$settings = [Windows.Forms.TableLayoutPanel]::new()
$settings.Dock = 'Fill'
$settings.ColumnCount = 3
$settings.RowCount = 9
[void]$settings.ColumnStyles.Add([Windows.Forms.ColumnStyle]::new('Absolute', 132))
[void]$settings.ColumnStyles.Add([Windows.Forms.ColumnStyle]::new('Percent', 100))
[void]$settings.ColumnStyles.Add([Windows.Forms.ColumnStyle]::new('Absolute', 90))
for ($row = 0; $row -lt 8; $row++) {
    [void]$settings.RowStyles.Add([Windows.Forms.RowStyle]::new('Absolute', 33))
}
[void]$settings.RowStyles.Add([Windows.Forms.RowStyle]::new('Percent', 100))
$workspace.Controls.Add($settings, 1, 1)
$name = [Windows.Forms.TextBox]::new()
$runnerBox = [Windows.Forms.TextBox]::new()
$runnerBox.Text = $Runner
$pickRunner = New-Button 'Browse'
$pickRunner.Dock = 'Fill'
$console = [Windows.Forms.ComboBox]::new()
$console.DropDownStyle = 'DropDownList'
$console.Items.AddRange(@('series-x', 'series-s'))
$console.SelectedIndex = 0
$output = [Windows.Forms.TextBox]::new()
$output.PlaceholderText = 'Match title output'
$vram = [Windows.Forms.ComboBox]::new()
$vram.DropDownStyle = 'DropDownList'
$vram.Items.AddRange(@('Automatic', '4', '8', '12'))
$vram.SelectedIndex = 0
$presetBox = [Windows.Forms.ComboBox]::new()
$presetBox.DropDownStyle = 'DropDownList'
$presetBox.Items.AddRange(@('Automatic', 'Balanced', 'Memory Light', 'Max FPS'))
$presetBox.SelectedIndex = 0
$offline = [Windows.Forms.CheckBox]::new()
$offline.Text = 'Use offline networking'
$uncapped = [Windows.Forms.CheckBox]::new()
$uncapped.Text = 'Uncap host presentation'
Add-Setting 0 'Title name' $name
Add-Setting 1 'Runner' $runnerBox
$settings.Controls.Add($pickRunner, 2, 1)
Add-Setting 2 'Console profile' $console
Add-Setting 3 'Window size' $output
Add-Setting 4 'VRAM budget (GiB)' $vram
Add-Setting 5 'Networking' $offline
Add-Setting 6 'Frame pacing' $uncapped
Add-Setting 7 'Preset' $presetBox
$status = [Windows.Forms.Label]::new()
$status.Dock = 'Fill'
$status.TextAlign = 'MiddleLeft'
$layout.Controls.Add($status, 0, 2)
$log = [Windows.Forms.TextBox]::new()
$log.Multiline = $true
$log.ReadOnly = $true
$log.ScrollBars = 'Both'
$log.WordWrap = $false
$log.Dock = 'Fill'
$log.BackColor = $panel
$log.ForeColor = $foreground
$log.Font = [Drawing.Font]::new('Consolas', 9)
$settings.Controls.Add($log, 0, 8)
$settings.SetColumnSpan($log, 3)

$job = @{ Active = $null; Action = ''; Progress = '' }
$status.AccessibleName = 'Runner status'
$log.AccessibleName = 'Runner output'

function Start-LauncherAction([string]$action, [string]$runner, [string[]]$arguments, [bool]$capture = $true) {
    $logDirectory = if ($capture) { Join-Path $dataRoot 'logs' } else { '' }
    $job.Active = Start-StrataRunner $runner $arguments $repo @{ STRATA_CACHE_DIR = $cacheRoot } $logDirectory
    $job.Action = $action
    $job.Progress = ''
    $log.Clear()
    $status.Text = "Started $action."
    Update-Selection $false
}

function Update-Selection([bool]$load = $true) {
    $selected = $library.SelectedIndex -ge 0
    $idle = $null -eq $job.Active
    $add.Enabled = $idle
    $profiles.Enabled = $idle
    $exportProfile.Enabled = $selected -and $idle
    $probe.Enabled = $idle
    $warm.Enabled = $idle
    $cancel.Enabled = -not $idle -and -not $job.Active.Canceled
    $library.Enabled = $idle
    $runnerBox.Enabled = $idle
    $pickRunner.Enabled = $idle
    foreach ($control in @($remove, $launch, $save, $saves, $name, $console, $output, $vram, $presetBox, $offline, $uncapped)) {
        $control.Enabled = $selected -and $idle
    }
    if ($selected -and $load) {
        $item = $entries[$library.SelectedIndex]
        $name.Text = $item.name
        $runnerBox.Text = if ($item.runner) { $item.runner } else { $Runner }
        $console.SelectedItem = $item.console
        if ($console.SelectedIndex -lt 0) { $console.SelectedIndex = 0 }
        $vram.SelectedItem = $item.vram
        if ($vram.SelectedIndex -lt 0) { $vram.SelectedIndex = 0 }
        $presetBox.SelectedItem = $item.preset
        if ($presetBox.SelectedIndex -lt 0) { $presetBox.SelectedIndex = 0 }
        $output.Text = $item.output
        $offline.Checked = [bool]$item.offline
        $uncapped.Checked = [bool]$item.uncapped
        if ($idle) { $status.Text = $item.exe }
    }
}

function Load-Library([int]$index) {
    $library.BeginUpdate()
    try {
        $library.Items.Clear()
        foreach ($item in $entries) { [void]$library.Items.Add($item.name) }
        if ($index -ge 0 -and $index -lt $library.Items.Count) { $library.SelectedIndex = $index }
    } finally { $library.EndUpdate() }
    Update-Selection
    if ($library.SelectedIndex -lt 0) { $status.Text = 'Add a title executable to begin.' }
}

function Save-Selection {
    $index = $library.SelectedIndex
    if ($index -lt 0) { throw 'Select a title.' }
    if ([string]::IsNullOrWhiteSpace($name.Text)) { throw 'Enter a title name.' }
    if ($output.Text.Trim() -and $output.Text.Trim() -notmatch '^[1-9]\d*[xX][1-9]\d*$') {
        throw 'Enter a window size such as 1920x1080.'
    }
    $item = @{}
    foreach ($key in $entries[$index].Keys) { $item[$key] = $entries[$index][$key] }
    $item.name = $name.Text.Trim()
    $item.runner = $runnerBox.Text.Trim()
    $item.console = [string]$console.SelectedItem
    $item.output = $output.Text.Trim()
    $item.vram = [string]$vram.SelectedItem
    $item.offline = $offline.Checked
    $item.uncapped = $uncapped.Checked
    $item.preset = [string]$presetBox.SelectedItem
    [void](New-StrataLaunchPlan $item $Runner $titleRoot $cacheRoot $Preset)
    $previous = $entries[$index]
    $entries[$index] = $item
    try { Save-Library } catch { $entries[$index] = $previous; throw }
    $library.Items[$index] = $item.name
    $item
}

function Invoke-Ui([scriptblock]$action) {
    try { & $action } catch {
        $status.Text = $_.Exception.Message
        $log.AppendText($_.Exception.Message + [Environment]::NewLine)
    }
}

function Add-LibraryEntry([Collections.IDictionary]$item) {
    for ($index = 0; $index -lt $entries.Count; $index++) {
        if ($entries[$index].exe -eq $item.exe) {
            $library.SelectedIndex = $index
            return
        }
    }
    $entries.Add($item)
    try { Save-Library } catch { $entries.RemoveAt($entries.Count - 1); throw }
    Load-Library ($entries.Count - 1)
}

$library.add_SelectedIndexChanged({ Update-Selection })
$importProfile.add_Click({ Invoke-Ui {
    $dialog = [Windows.Forms.OpenFileDialog]::new()
    try {
        $dialog.Filter = 'Launcher profile (*.json)|*.json'
        $dialog.CheckFileExists = $true
        if ($dialog.ShowDialog($form) -ne 'OK') { return }
        $item = Get-Content -LiteralPath $dialog.FileName -Raw | ConvertFrom-Json -AsHashtable
        if ($item -isnot [Collections.IDictionary]) { throw 'A launch profile must be a JSON object.' }
        [void](New-StrataLaunchPlan $item $Runner $titleRoot $cacheRoot $Preset)
        if (-not $item.name) { $item.name = [IO.Path]::GetFileNameWithoutExtension($item.exe) }
        if ($item.name -isnot [string] -or [string]::IsNullOrWhiteSpace($item.name)) {
            throw 'The profile name must be text.'
        }
        Add-LibraryEntry $item
    } finally { $dialog.Dispose() }
} })
$exportProfile.add_Click({ Invoke-Ui {
    $dialog = [Windows.Forms.SaveFileDialog]::new()
    try {
        $dialog.Filter = 'Launcher profile (*.json)|*.json'
        $dialog.DefaultExt = 'json'
        $dialog.FileName = 'strata-profile.json'
        if ($dialog.ShowDialog($form) -eq 'OK') {
            $item = Save-Selection
            [IO.File]::WriteAllText($dialog.FileName, (ConvertTo-Json -InputObject $item -Depth 4))
            $status.Text = 'Profile exported.'
        }
    } finally { $dialog.Dispose() }
} })
$add.add_Click({ Invoke-Ui {
    $file = Select-Executable 'Add an unpacked title'
    if (-not $file) { return }
    Add-LibraryEntry @{ exe = $file; name = [IO.Path]::GetFileNameWithoutExtension($file); runner = $Runner;
        console = 'series-x'; output = ''; vram = 'Automatic'; preset = 'Automatic'; offline = $false; uncapped = $false }
} })
$remove.add_Click({ Invoke-Ui {
    $index = $library.SelectedIndex
    $previous = $entries[$index]
    $entries.RemoveAt($index)
    try { Save-Library } catch { $entries.Insert($index, $previous); throw }
    Load-Library ([Math]::Min($index, $entries.Count - 1))
} })
$pickRunner.add_Click({ Invoke-Ui {
    $file = Select-Executable 'Choose strata-cli.exe'
    if ($file) { $runnerBox.Text = $file }
} })
$save.add_Click({ Invoke-Ui { [void](Save-Selection); $status.Text = 'Settings saved.' } })
$launch.add_Click({ Invoke-Ui {
    $item = Save-Selection
    if (-not (Test-Path -LiteralPath $item.exe -PathType Leaf)) { throw 'The title executable was moved or deleted.' }
    $hardware = Get-LauncherPreflight $runnerBox.Text
    $plan = New-StrataLaunchPlan $item $Runner $titleRoot $cacheRoot $Preset $hardware.DedicatedVramBytes $hardware.TotalRamBytes
    Start-LauncherAction 'play' $plan.runner $plan.arguments
    $status.Text = "Running $($item.name) with the $($plan.preset) preset."
} })
$probe.add_Click({ Invoke-Ui {
    Start-LauncherAction 'probe' $runnerBox.Text @('probe')
    $status.Text = 'Probing available Vulkan adapters.'
} })
$warm.add_Click({ Invoke-Ui {
    Start-LauncherAction 'warm' $runnerBox.Text @('warm', (Join-Path $cacheRoot 'pipelines'), '--progress-json')
    $status.Text = 'Warming captured pipelines.'
} })
$cancel.add_Click({ Invoke-Ui {
    Stop-StrataRunner $job.Active
    if ($job.Active.Canceled) { $status.Text = "Canceling $($job.Action)." }
    Update-Selection $false
} })
$saves.add_Click({ Invoke-Ui {
    $item = $entries[$library.SelectedIndex]
    Start-LauncherAction 'data-path' $runnerBox.Text @('data-path', $item.exe, '--data-root', $titleRoot) $false
} })
$updates.add_Click({ Invoke-Ui {
    $url = [Diagnostics.ProcessStartInfo]::new('https://github.com/HyperExtendedReality/strata/releases')
    $url.UseShellExecute = $true
    [void][Diagnostics.Process]::Start($url)
} })

$timer = [Windows.Forms.Timer]::new()
$timer.Interval = 250
$timer.add_Tick({
    $active = $job.Active
    if ($null -eq $active) { return }
    Invoke-Ui {
        $complete = $false
        try {
            $result = Receive-StrataRunner $active $job.Action
            if (-not $result) {
                if ($job.Action -eq 'warm' -and -not $active.Canceled) {
                    $progress = Get-Content -LiteralPath $active.OutFile -Tail 16 -ErrorAction SilentlyContinue |
                        Where-Object { $_.StartsWith('{') } | Select-Object -Last 1
                    if ($progress -and $progress -ne $job.Progress) {
                        $log.AppendText($progress + [Environment]::NewLine)
                        $job.Progress = $progress
                        $event = $progress | ConvertFrom-Json -AsHashtable -ErrorAction SilentlyContinue
                        switch ($event.event) {
                            'start' { $status.Text = "Warming $($event.total) captured pipelines." }
                            'pipeline' { $status.Text = "Pipeline $($event.job) $($event.status)." }
                            'summary' { $status.Text = "Warm-up compiled $($event.compiled), failed $($event.failed), pending $($event.pending)." }
                        }
                    }
                }
                return
            }
            $complete = $true
            if ($result.action -eq 'data-path' -and $result.state -eq 'succeeded') {
                Open-Folder (Join-Path $result.stdout.Trim() 'saves')
            } else {
                $body = $result.stdout
                if ($result.action -eq 'probe') {
                    $preflight = Get-LauncherPreflight $runnerBox.Text | Format-List | Out-String
                    $body = $preflight.Trim() + [Environment]::NewLine + [Environment]::NewLine + $body
                }
                $log.Text = ($body, $result.stderr | Where-Object { $_ }) -join [Environment]::NewLine
            }
            $status.Text = switch ($result.state) {
                'succeeded' { "$($result.action) complete." }
                'canceled' { "$($result.action) canceled." }
                'failed' { "$($result.action) failed with exit code $($result.exitCode). See the runner output." }
            }
        } catch {
            $complete = $true
            Stop-StrataRunner $active
            throw
        } finally {
            if ($complete) {
                $job.Active = $null
                Close-StrataRunner $active
                Update-Selection $false
            }
        }
    }
})

Load-Library 0
if ($libraryRecovery) { $status.Text = $libraryRecovery }
$timer.Start()
try { [void]$form.ShowDialog() } finally {
    $timer.Dispose()
    if ($job.Active) {
        try {
            Stop-StrataRunner $job.Active
            [void]$job.Active.Process.WaitForExit(2000)
            $drains = [Threading.Tasks.Task[]]@($job.Active.Stdout, $job.Active.Stderr)
            try { [void][Threading.Tasks.Task]::WaitAll($drains, 2000) } catch [AggregateException] {}
        } finally { Close-StrataRunner $job.Active }
    }
    $profileMenu.Dispose()
    $form.Dispose()
}

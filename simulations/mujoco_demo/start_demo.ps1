param([switch]$Auto,[switch]$Perception,[switch]$MovingHand,[switch]$Vision,[switch]$MissOnce,[switch]$Headless,[switch]$Check,[int]$Seed=0,[double]$Threshold=0.05,[int]$MicDevice=-1,[string]$Distro='Ubuntu',[string]$LinuxUser,[string]$VisionPython,[string]$Python)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (-not $Python) {
    $Python=Join-Path $repo '.venv_demo/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $Python)) { $Python='python' }
}
if ($Perception) {
    $arguments=@((Join-Path $PSScriptRoot 'team_perception.py'),'--distro',$Distro,'--threshold',$Threshold.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    if ($LinuxUser) {$arguments+=@('--user',$LinuxUser)}
    if ($VisionPython) {$arguments+=@('--vision-python',$VisionPython)}
    if ($MicDevice -ge 0) {$arguments+=@('--mic-device',"$MicDevice")}
    if ($Check) {$arguments+='--check'}
} else {
    $arguments=@((Join-Path $PSScriptRoot 'physical_demo.py'),'--seed',"$Seed")
    if ($Auto) {$arguments+='--auto'}
    if ($MovingHand) {$arguments+='--moving-hand'}
    if ($Vision) {$arguments+='--vision'}
    if ($MissOnce) {$arguments+='--miss-once'}
    if ($Headless) {$arguments+='--headless'}
}
& $Python @arguments
exit $LASTEXITCODE

$ErrorActionPreference = 'Stop'
$zorn = ".\target\release\zorn.exe"
$specs = "benchmarks\specs"

function RunBench($label, $argStr) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = (Resolve-Path $zorn).Path
  $psi.Arguments = $argStr
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.UseShellExecute = $false
  $p = New-Object System.Diagnostics.Process
  $p.StartInfo = $psi
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $p.Start() | Out-Null
  $o = $p.StandardOutput.ReadToEndAsync()
  $e = $p.StandardError.ReadToEndAsync()
  $peak = 0L
  while (-not $p.HasExited) {
    try { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch {}
    Start-Sleep -Milliseconds 15
  }
  $sw.Stop()
  try { if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch {}
  $mb = [math]::Round($peak / 1MB, 1)
  $ms = [math]::Round($sw.Elapsed.TotalMilliseconds, 1)
  Write-Output "=== $label | Wall: ${ms} ms | Peak RAM: ${mb} MB ==="
  ($o.Result -split "`r?`n" | Where-Object { $_ -match "^\[zorn\]" }) | ForEach-Object { Write-Output "  $_" }
  $p.Dispose()
}

RunBench "DieHard (6-step trace)" "check $specs\DieHard.tla $specs\DieHard.cfg --int-width 8"
RunBench "MissionariesAndCannibals (11-step trace)" "check $specs\MissionariesAndCannibals.tla $specs\MissionariesAndCannibals.cfg --int-width 8"
RunBench "Peterson (42 states)" "check $specs\Peterson.tla $specs\Peterson_NoRef.cfg --int-width 8 -workers 8"
RunBench "TwoPhaseCommit 6-RM" "check examples\two_phase_commit.tla examples\two_phase_commit_6rm.cfg -workers 8 --no-por"
RunBench "TwoPhaseCommit 7-RM" "check examples\two_phase_commit.tla $specs\two_phase_commit_7rm.cfg -workers 8 --no-por"
RunBench "TwoPhaseCommit 7-RM (low-mem)" "check examples\two_phase_commit.tla $specs\two_phase_commit_7rm.cfg -workers 8 --low-mem"
RunBench "EWD840 N=7 (WF liveness)" "check $specs\EWD840.tla $specs\EWD840_N7.cfg --int-width 8 -workers 8"
RunBench "EWD840 N=8 (WF liveness)" "check $specs\EWD840.tla $specs\EWD840_N8.cfg --int-width 8 -workers 8"
RunBench "EWD840 N=8 (low-mem safety)" "check $specs\EWD840.tla $specs\EWD840_N8.cfg --int-width 8 -workers 8 --low-mem --no-liveness"
RunBench "DiningPhilosophers N=9 (9 SF)" "check $specs\DiningPhilosophers.tla $specs\DiningPhilosophers_N9.cfg --int-width 8 -workers 8"
RunBench "DiningPhilosophers N=11 (11 SF)" "check $specs\DiningPhilosophers.tla $specs\DiningPhilosophers_N11.cfg --int-width 8 -workers 8"

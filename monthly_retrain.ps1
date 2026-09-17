# =============================================================================
# MLB HR Model — Monthly Retrain Script
# =============================================================================
# Pulls prediction CSVs down from GitHub, rebuilds current season months,
# retrains the model, exports the slim carry-forward table, and pushes
# everything back so GitHub Actions picks it up.
#
# The VPS is gone — all scheduled runs now happen in GitHub Actions
# (.github/workflows/). That changes two things versus the old flow:
#   - Prediction CSVs arrive via `git pull`, not scp from the server.
#   - The slim 90-day train table MUST be regenerated and committed, because
#     the Actions runners have no access to the multi-GB full tables.
#
# Usage:
#   .\monthly_retrain.ps1                        # default: refresh current season
#   .\monthly_retrain.ps1 -FullRebuild           # wipe + rebuild all 5 seasons
#   .\monthly_retrain.ps1 -DryRun                # show what would happen, no changes
#
# Requirements:
#   - Python venv at .venv\Scripts\python.exe
#   - git remote configured and authenticated
# =============================================================================

param(
    [switch]$FullRebuild,
    [switch]$DryRun
)

# ── CONFIG ────────────────────────────────────────────────────────────────────
$PYTHON       = ".venv\Scripts\python.exe"
$CURRENT_YEAR = (Get-Date).Year
$LOG_FILE     = "logs\monthly_retrain_$(Get-Date -Format 'yyyy-MM-dd').log"

# ── HELPERS ───────────────────────────────────────────────────────────────────
function Log {
    param([string]$msg, [string]$color = "White")
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] $msg" -ForegroundColor $color
    Add-Content -Path $LOG_FILE -Value "[$ts] $msg"
}

function Run {
    param([string]$cmd, [string]$desc)
    Log "→ $desc" "Cyan"
    if ($DryRun) {
        Log "  [DRY RUN] Would run: $cmd" "Yellow"
        return
    }
    $output = Invoke-Expression $cmd 2>&1
    $output | ForEach-Object { Add-Content -Path $LOG_FILE -Value $_ }
    if ($LASTEXITCODE -ne 0) {
        Log "✗ FAILED: $desc" "Red"
        Log "  Exit code: $LASTEXITCODE" "Red"
        exit 1
    }
    Log "✓ Done: $desc" "Green"
}

# ── SETUP ─────────────────────────────────────────────────────────────────────
New-Item -ItemType Directory -Force -Path "logs" | Out-Null
New-Item -ItemType Directory -Force -Path "data\predictions" | Out-Null

Log "=" * 60 "Magenta"
Log "MLB HR MODEL — MONTHLY RETRAIN" "Magenta"
Log "Date      : $(Get-Date -Format 'yyyy-MM-dd HH:mm')" "Magenta"
Log "Mode      : $(if ($FullRebuild) { 'FULL REBUILD' } elseif ($DryRun) { 'DRY RUN' } else { 'CURRENT SEASON REFRESH' })" "Magenta"
Log "Log file  : $LOG_FILE" "Magenta"
Log "=" * 60 "Magenta"

# ── STEP 1: Pull prediction CSVs from GitHub ──────────────────────────────────
Log ""
Log "STEP 1/6 — Pulling prediction CSVs from GitHub" "Yellow"
Log "GitHub Actions commits every pass to data\predictions\; isotonic"
Log "recalibration in train.py reads them back."

if ($DryRun) {
    Log "  [DRY RUN] Would run: git pull --rebase --autostash" "Yellow"
} else {
    $result = git pull --rebase --autostash 2>&1
    $result | ForEach-Object { Add-Content -Path $LOG_FILE -Value $_ }
    if ($LASTEXITCODE -eq 0) {
        $count = (Get-ChildItem "data\predictions\*.csv" -ErrorAction SilentlyContinue).Count
        Log "✓ Pulled from GitHub ($count prediction CSVs in data\predictions\)" "Green"
    } else {
        Log "⚠ git pull failed — continuing with existing local CSVs" "Yellow"
        Log "  Resolve the conflict manually if this keeps happening." "Yellow"
    }
}

# ── STEP 2: Delete stale parquets ────────────────────────────────────────────
Log ""
Log "STEP 2/6 — Clearing stale feature parquets" "Yellow"

if ($FullRebuild) {
    Log "Full rebuild: deleting ALL monthly parquets and combined table"
    if (-not $DryRun) {
        Get-ChildItem "data\processed\train_table_*-*-*_to_*-*-*.parquet" -ErrorAction SilentlyContinue | Remove-Item
        Remove-Item "data\processed\train_table_2021_2026_full.parquet" -ErrorAction SilentlyContinue
        Remove-Item "data\processed\train_table_TEST*.parquet" -ErrorAction SilentlyContinue
        Log "✓ Deleted all monthly parquets" "Green"
    } else {
        Log "  [DRY RUN] Would delete all data\processed\train_table_*_to_*.parquet" "Yellow"
    }
} else {
    Log "Partial refresh: deleting only $CURRENT_YEAR monthly parquets"
    if (-not $DryRun) {
        Get-ChildItem "data\processed\train_table_$CURRENT_YEAR*.parquet" -ErrorAction SilentlyContinue | Remove-Item
        Remove-Item "data\processed\train_table_2021_2026_full.parquet" -ErrorAction SilentlyContinue
        $deleted = (Get-ChildItem "data\processed\train_table_$CURRENT_YEAR*.parquet" -ErrorAction SilentlyContinue).Count
        Log "✓ Deleted $CURRENT_YEAR parquets (combined table will be rebuilt)" "Green"
    } else {
        Log "  [DRY RUN] Would delete data\processed\train_table_$CURRENT_YEAR*.parquet" "Yellow"
    }
}

# ── STEP 3: Rebuild feature tables ───────────────────────────────────────────
Log ""
Log "STEP 3/6 — Rebuilding feature tables" "Yellow"
if ($FullRebuild) {
    Log "This will take 2-4 hours for a full 5-season rebuild"
} else {
    Log "This will take 20-40 min for current season months only"
}

Run "$PYTHON -m src.features.build_features_multi_season" "Build feature tables"

# ── STEP 4: Retrain model ────────────────────────────────────────────────────
Log ""
Log "STEP 4/6 — Retraining model" "Yellow"
Run "$PYTHON -m src.model.train" "Train model"

# ── STEP 5: Export slim carry-forward table ──────────────────────────────────
# GitHub Actions runners only get what is committed. The full 2021-2026 table
# is far too large for git, so export the last 90 days — enough to cover every
# rolling window (max 30d) plus carry-forward lookback.
Log ""
Log "STEP 5/6 — Exporting slim 90-day table for GitHub Actions" "Yellow"
Run "$PYTHON scripts\export_slim_table.py" "Export slim train table"

# ── STEP 6: Commit and push ───────────────────────────────────────────────────
Log ""
Log "STEP 6/6 — Committing and pushing to GitHub" "Yellow"

$commit_msg = if ($FullRebuild) {
    "chore: full rebuild retrain $(Get-Date -Format 'yyyy-MM-dd')"
} else {
    "chore: monthly retrain with fresh $CURRENT_YEAR data $(Get-Date -Format 'yyyy-MM-dd')"
}

if (-not $DryRun) {
    # Stage model and any changed source files
    Run "git add models\hr_model_lightgbm_calibrated_2021_2026.joblib" "Stage model"

    # Stage the train marker so the nightly recal workflow sees the updated
    # last-trained game_date and no-ops until the next monthly retrain.
    if (Test-Path "models\last_trained_game_date.txt") {
        Run "git add models\last_trained_game_date.txt" "Stage train marker"
    }

    # Stage the HP ump target-encoding lookup so Actions inference applies
    # the same hp_ump_hr_factor used at train time.
    if (Test-Path "models\ump_factor_lookup.json") {
        Run "git add models\ump_factor_lookup.json" "Stage ump factor lookup"
    }

    # Stage the slim table — without this, every GitHub Actions run fails with
    # "No train_table_*.parquet found in data/processed."
    if (Test-Path "data\processed\train_table_slim_90d.parquet") {
        Run "git add -f data\processed\train_table_slim_90d.parquet" "Stage slim train table"
    } else {
        Log "⚠ Slim table missing — GitHub Actions runs will fail until it exists" "Red"
    }

    # Also stage any modified source files
    $changed = git diff --name-only 2>$null
    if ($changed) {
        Run "git add src\" "Stage source changes"
    }

    # Check if there's anything to commit
    $status = git status --porcelain 2>$null
    if ($status) {
        Run "git commit -m `"$commit_msg`"" "Commit"
        Run "git push" "Push to GitHub"
        Log "✓ Pushed — GitHub Actions picks up the new model on its next run" "Green"
    } else {
        Log "Nothing to commit — model unchanged" "Yellow"
    }
} else {
    Log "  [DRY RUN] Would commit: $commit_msg" "Yellow"
    Log "  [DRY RUN] Would push to GitHub" "Yellow"
}

# ── SUMMARY ───────────────────────────────────────────────────────────────────
Log ""
Log "=" * 60 "Magenta"
Log "RETRAIN COMPLETE" "Green"
Log "Log saved to: $LOG_FILE" "Magenta"
Log "=" * 60 "Magenta"

# Print last model metrics from log
Log ""
Log "Model metrics from this run:" "Cyan"
if (-not $DryRun) {
    $train_log = Get-Content $LOG_FILE -ErrorAction SilentlyContinue |
        Where-Object { $_ -match "ROC-AUC|Log loss|Top 10%|Top 1%" } |
        Select-Object -Last 6
    $train_log | ForEach-Object { Log "  $_" "White" }
}

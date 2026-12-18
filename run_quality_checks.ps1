param(
    [switch]$IncludeGeneration
)
$ErrorActionPreference = "Stop"
Write-Host "[1/3] Running unit tests..." -ForegroundColor Cyan
python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed. See output above." }
Write-Host "[2/3] Running 50-question retrieval evaluation (hybrid, top_k=5)..." -ForegroundColor Cyan
python -m evaluate --top-k 5 --retrieval-mode hybrid --skip-generation
if ($LASTEXITCODE -ne 0) { throw "Retrieval evaluation failed." }
if ($IncludeGeneration) {
    Write-Host "[3/3] Running answer-generation evaluation (maximum 5 calls in this run)..." -ForegroundColor Cyan
    python -m evaluate --top-k 5 --retrieval-mode hybrid --max-calls 5
    if ($LASTEXITCODE -ne 0) { throw "Generation evaluation failed." }
    Write-Host "To continue later, run: python -m evaluate --top-k 5 --retrieval-mode hybrid --max-calls 5 --resume" -ForegroundColor Yellow
} else {
    Write-Host "[3/3] Skipped generation evaluation. Use -IncludeGeneration for a five-call generation batch. Resume in a later quota window." -ForegroundColor Yellow
}
Write-Host "Finished. Reports are in .\\reports\\" -ForegroundColor Green

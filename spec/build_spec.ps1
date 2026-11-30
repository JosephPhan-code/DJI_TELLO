# Build script for DJI_TELLO_TECHNICAL_SPECIFICATION.tex (XeLaTeX + BibTeX)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    xelatex -interaction=nonstopmode -halt-on-error DJI_TELLO_TECHNICAL_SPECIFICATION.tex
    bibtex DJI_TELLO_TECHNICAL_SPECIFICATION
    xelatex -interaction=nonstopmode -halt-on-error DJI_TELLO_TECHNICAL_SPECIFICATION.tex
    xelatex -interaction=nonstopmode -halt-on-error DJI_TELLO_TECHNICAL_SPECIFICATION.tex
    Write-Host "Build completed cleanly -> $PSScriptRoot\DJI_TELLO_TECHNICAL_SPECIFICATION.pdf" -ForegroundColor Green
} finally {
    Pop-Location
}

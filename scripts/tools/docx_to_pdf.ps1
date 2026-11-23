# Convierte un .docx a PDF con Microsoft Word (COM) e informa el número de páginas.
# Uso: powershell -File scripts\tools\docx_to_pdf.ps1 -In ruta\doc.docx -Out ruta\doc.pdf
param([Parameter(Mandatory = $true)][string]$In, [Parameter(Mandatory = $true)][string]$Out)
$inFull = (Resolve-Path $In).Path
$outFull = [System.IO.Path]::GetFullPath($Out)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($inFull, $false, $true)
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)   # wdStatisticPages
    $words = $doc.ComputeStatistics(0)   # wdStatisticWords
    $doc.SaveAs([ref]$outFull, [ref]17)  # wdFormatPDF
    $doc.Close($false)
    "paginas=$pages palabras=$words pdf=$outFull"
}
finally {
    $word.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
}

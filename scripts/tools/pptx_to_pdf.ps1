# Convierte un .pptx a PDF con Microsoft PowerPoint (COM) para revisión visual.
# Uso: powershell -File scripts\tools\pptx_to_pdf.ps1 -In deck.pptx -Out deck.pdf
param([Parameter(Mandatory = $true)][string]$In, [Parameter(Mandatory = $true)][string]$Out)
$inFull = (Resolve-Path $In).Path
$outFull = [System.IO.Path]::GetFullPath($Out)
$pp = New-Object -ComObject PowerPoint.Application
try {
    # Open(FileName, ReadOnly, Untitled, WithWindow)
    $pres = $pp.Presentations.Open($inFull, -1, 0, 0)
    $pres.SaveAs($outFull, 32)   # ppSaveAsPDF
    "diapositivas=$($pres.Slides.Count) pdf=$outFull"
    $pres.Close()
}
finally {
    $pp.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($pp)
}

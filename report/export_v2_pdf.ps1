param(
    [string]$Docx = (Join-Path $PSScriptRoot 'BioMorph_V2_Research_Report.docx')
)
$ErrorActionPreference = 'Stop'
$wordPath = (Resolve-Path -LiteralPath $Docx).Path
$pdfPath = [IO.Path]::ChangeExtension($wordPath, '.pdf')
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$document = $null
try {
    $document = $word.Documents.Open($wordPath, $false, $true)
    $document.ExportAsFixedFormat($pdfPath, 17)
    Write-Output $pdfPath
}
finally {
    if ($null -ne $document) { $document.Close($false) }
    $word.Quit()
}

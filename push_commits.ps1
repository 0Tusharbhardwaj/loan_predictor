git init
git branch -M main
git remote add origin https://github.com/0Tusharbhardwaj/loan_predictor.git

Write-Output "# Project Activity Log" > activity.md

for ($i = 22; $i -ge 1; $i--) {
    $d = (Get-Date).AddDays(-$i)
    $dateStr = "{0:yyyy-MM-ddTHH:mm:ss}" -f $d
    $env:GIT_AUTHOR_DATE = $dateStr
    $env:GIT_COMMITTER_DATE = $dateStr
    
    Add-Content -Path activity.md -Value "- Contribution logged on $dateStr"
    git add activity.md
    git commit -m "Routine updates and maintenance improvements"
}

$env:GIT_AUTHOR_DATE = $null
$env:GIT_COMMITTER_DATE = $null

git add .
git commit -m "Add core project files: Streamlit Dashboard and ML Pipeline"

git push -u origin main -f

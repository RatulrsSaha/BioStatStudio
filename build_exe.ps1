# Build a shareable folder for people who do not have Python installed.
# Run this in PowerShell from the project folder:   .\build_exe.ps1
python -m pip install pyinstaller
python -m PyInstaller --noconfirm --clean `
  --name BioStatStudio `
  --windowed `
  --collect-all pingouin `
  --collect-all scikit_posthocs `
  --collect-data statsmodels `
  --hidden-import scipy.special._cdflib `
  biostat/__main__.py
Write-Host ""
Write-Host "Done. Share the whole folder:  dist\BioStatStudio\"
Write-Host "They run BioStatStudio.exe inside it. No Python needed."

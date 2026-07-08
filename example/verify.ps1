$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Build = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $Build | Out-Null

function Get-Tool($Name) {
    $Command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($Command) {
        return $Command.Source
    }
    return $null
}

$Gxx = Get-Tool "g++"
$Clangxx = Get-Tool "clang++"
$Cl = Get-Tool "cl"

if ($Gxx) {
    & $Gxx -std=c++17 -I$Root -shared -o (Join-Path $Build "c_bindings.dll") (Join-Path $Root "c_bindings.cpp")
    & $Gxx -std=c++17 -I$Root -o (Join-Path $Build "use_from_c.exe") (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_c.c")
    & $Gxx -std=c++17 -I$Root -o (Join-Path $Build "use_from_cpp.exe") (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_cpp.cpp")
} elseif ($Clangxx) {
    & $Clangxx -std=c++17 -I$Root -shared -o (Join-Path $Build "c_bindings.dll") (Join-Path $Root "c_bindings.cpp")
    & $Clangxx -std=c++17 -I$Root -o (Join-Path $Build "use_from_c.exe") (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_c.c")
    & $Clangxx -std=c++17 -I$Root -o (Join-Path $Build "use_from_cpp.exe") (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_cpp.cpp")
} elseif ($Cl) {
    Push-Location $Build
    try {
        & $Cl /EHsc /std:c++17 /I$Root /LD (Join-Path $Root "c_bindings.cpp") /Fe:c_bindings.dll
        & $Cl /EHsc /std:c++17 /I$Root (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_c.c") /Fe:use_from_c.exe
        & $Cl /EHsc /std:c++17 /I$Root (Join-Path $Root "c_bindings.cpp") (Join-Path $Root "use_from_cpp.cpp") /Fe:use_from_cpp.exe
    } finally {
        Pop-Location
    }
} else {
    throw "No C++ compiler found. Install g++, clang++, or run from a Developer PowerShell with cl.exe available."
}

& (Join-Path $Build "use_from_c.exe")
& (Join-Path $Build "use_from_cpp.exe")
python (Join-Path $Root "use_from_python.py")

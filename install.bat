@echo off
REM Install for crispz (Windows).
REM
REM Default: an ISOLATED .venv (it does NOT inherit the global site-packages)
REM installed from requirements-lock.txt -> a reproducible environment, versions
REM under control, no risk of breaking another project. It downloads its own
REM torch (~3.5 GB).
REM
REM   --shared    the old behaviour: a --system-site-packages venv that INHERITS
REM               the global torch. Lighter on the disk, but it also inherits
REM               diffusers/accelerate/numpy/pillow -> versions nobody chose, and
REM               shared with the other crispz forks.
REM   --no-venv   installs straight onto the current Python.

setlocal enabledelayedexpansion
cd /d "%~dp0"
REM pip builds trustmark from an sdist whose setup.py reads a file as cp1252 and dies
REM on it ("charmap codec can't decode byte 0x90"); UTF-8 mode fixes it for every build.
set PYTHONUTF8=1

REM The symbol expected for this model family. The ONLY line that differs between
REM crispz-studio (ZImage), crispz-krea2 (Krea2), crispz-qwen-edit (Qwen), crispz-klein
REM (FLUX.2), crispz-flux3 (FLUX.3) and crispz-moss: MOSS-Image's pipeline is vendored
REM (third_party\moss_image), what pins the stack is its Qwen3.5-9B text encoder in
REM transformers (5.21 or later).
set CHECK_MODULE=transformers
set CHECK_PIPE=Qwen3_5Model

REM --- flags ---
set USE_VENV=1
set ISOLATED=1
set FACESWAP=1
set FACESWAP_MODEL=0
:argloop
if "%~1"=="" goto argdone
if /I "%~1"=="--no-venv" set USE_VENV=0
if /I "%~1"=="--system" set USE_VENV=0
if /I "%~1"=="--shared" set ISOLATED=0
if /I "%~1"=="--no-faceswap" set FACESWAP=0
if /I "%~1"=="--faceswap-model" set FACESWAP_MODEL=1
shift
goto argloop
:argdone
if "!USE_VENV!"=="0" set ISOLATED=0

echo === crispz - install Windows ===
if "!ISOLATED!"=="1" (
    echo Mode: ISOLATED venv ^(reproducible, dedicated torch^)
) else (
    echo Mode: shared / system venv ^(inherits the global torch^)
)
echo.

REM 1) The base Python. 3.11 or newer: diffusers 0.42.1 (FLUX.3) and Pillow 13 are
REM    not published for 3.10 (checked 2026-10-28, "Requires-Python >=3.11"). The lock
REM    was validated on 3.13; 3.12 and 3.11 are accepted.
where py >nul 2>&1
if errorlevel 1 (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python not found. Install Python 3.11+ ^(3.13 advised^) from python.org.
        exit /b 1
    )
    set PYCMD=python
) else (
    set PYCMD=py
    for %%v in (3.11 3.12 3.13) do (
        py -%%v -c "import sys" >nul 2>&1
        if not errorlevel 1 set PYCMD=py -%%v
    )
)
!PYCMD! -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] !PYCMD! is older than 3.11. diffusers 0.42.1 ^(FLUX.3^) needs Python 3.11+.
    exit /b 1
)
echo Base Python: !PYCMD!
!PYCMD! --version
echo.

REM 2) torch + CUDA. In ISOLATED mode torch comes from requirements-lock.txt: we
REM    check nothing here. In shared/system mode, it must already be present.
if "!ISOLATED!"=="1" (
    echo Isolated mode: torch is installed in the venv from the lock. Nothing to check.
) else (
    !PYCMD! -c "import torch,sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 2)"
    if errorlevel 2 (
        echo.
        echo [WARN] PyTorch present but CUDA unavailable. Generating on the CPU will be very slow.
        goto torch_ok
    )
    if errorlevel 1 (
        echo.
        echo [ERROR] PyTorch not found. Install your PyTorch + CUDA build first, then run this again.
        echo Example ^(CUDA 12.8^): !PYCMD! -m pip install torch --index-url https://download.pytorch.org/whl/cu128
        echo Or run again without --shared for an isolated venv that installs its own torch.
        exit /b 1
    )
)
:torch_ok
echo.

REM 3) A broken xformers ? neutralise it SYSTEM-side. Only useful when the venv
REM    inherits the global one (--shared mode) or under --no-venv.
if not "!ISOLATED!"=="1" (
    !PYCMD! -c "import xformers.ops" >nul 2>&1
    if not errorlevel 1 (
        echo xformers OK.
    ) else (
        !PYCMD! -c "import xformers" >nul 2>&1
        if not errorlevel 1 (
            echo [WARN] xformers installed but does not load ^(torch DLL/ABI mismatch^). Uninstalling.
            !PYCMD! -m pip uninstall -y xformers
        )
    )
    echo.
)

REM 4) venv
set RUNPY=!PYCMD!
if "!USE_VENV!"=="1" (
    if not exist ".venv\Scripts\python.exe" (
        if "!ISOLATED!"=="1" (
            echo Creating the .venv ^(ISOLATED^)...
            !PYCMD! -m venv .venv
        ) else (
            echo Creating the .venv ^(--system-site-packages: inherits torch^)...
            !PYCMD! -m venv --system-site-packages .venv
        )
    ) else (
        echo .venv already there, reused as is.
        echo   For a clean start: delete .venv then run this again.
    )
    if exist ".venv\Scripts\python.exe" (
        set RUNPY=.venv\Scripts\python.exe
        .venv\Scripts\python.exe -m pip install --quiet --upgrade pip setuptools wheel
    ) else (
        echo [WARN] could not create the venv -^> falling back to the current Python.
    )
) else (
    echo Mode --no-venv: installing on the current Python.
)
echo Install interpreter: !RUNPY!
echo.

REM 5) Install the deps. In isolated mode we prefer the lock (exact, validated
REM    versions, torch cu128 included). Otherwise requirements.txt (wide bounds).
set REQFILE=requirements.txt
if "!ISOLATED!"=="1" if exist "requirements-lock.txt" set REQFILE=requirements-lock.txt
echo Installing the dependencies from !REQFILE! ...
if "!REQFILE!"=="requirements-lock.txt" echo   ^(includes torch cu128, ~3.5 GB to download the first time^)
REM Pillow is filtered out of the file: gradio 5.50 declares pillow^<12 and would
REM refuse to resolve with the 13.x pin. It is installed just after, with --no-deps.
REM The pin stays in the lock so that Dependabot sees the fixed version.
REM onnxruntime (the CPU build) is filtered out too: rembg pulls it as a dependency,
REM and once installed it HIDES onnxruntime-gpu at import time (the same module name,
REM the CPU one wins) -^> faceswap, GFPGAN/CodeFormer and rembg fall back silently
REM to the CPU although onnxruntime-gpu is there. We keep the GPU build only.
REM rembg is filtered out too and installed AFTER Pillow 13: every rembg since 2.0.75
REM requires pillow^>=12.1 while gradio 5.50 requires pillow^<12, so no resolver can
REM install the three together ^(ResolutionImpossible, seen 2026-10-28^). Installed last,
REM pip resolves rembg against the Pillow 13 already in place and only WARNS about
REM gradio's bound, which this code base ignores on purpose.
set "REQTMP=%TEMP%\cz_req_nopillow.txt"
findstr /V /B /C:"pillow==" /C:"onnxruntime==" /C:"rembg==" "!REQFILE!" > "!REQTMP!"
!RUNPY! -m pip install -r "!REQTMP!"
if errorlevel 1 (
    echo [ERROR] pip install failed. Check the log above.
    exit /b 1
)
echo.

REM 5bis) Pillow, installed APART and with --no-deps.
REM   gradio 5.50 declares "pillow<12.0", but the Pillow CVEs (including the ones
REM   reachable through the images the user opens) are only fixed in 13.0 (Dependabot
REM   on 2026-10-28: every open Pillow alert says ^< 13.0.0). That bound of gradio's is
REM   conservative: checked against this code base with Pillow 13 (smoke test, image
REM   tests), it works. So we install it afterwards, without triggering again the
REM   resolution that would refuse the combination.
set "PILLOW_PIN=pillow==13.0.0"
echo Installing !PILLOW_PIN! ^(apart: works around gradio's pillow^<12 bound^)...
!RUNPY! -m pip install --no-deps --upgrade "!PILLOW_PIN!"
if errorlevel 1 echo [WARN] Pillow install failed -^> inherited version kept.
echo.

REM 5ter) rembg (the Remove BG tab), after Pillow 13: see the note above step 5. The
REM   version is the lock's; in non-isolated mode requirements-extra.txt asks for the
REM   same ^(^>=2.0.82, the Dependabot fix^).
set "REMBG_PIN=rembg==2.0.86"
echo Installing !REMBG_PIN! ^(after Pillow 13: rembg wants pillow^>=12.1, gradio ^<12^)...
!RUNPY! -m pip install "!REMBG_PIN!"
if errorlevel 1 echo [WARN] rembg install failed -^> the Remove BG tab stays off.
REM 5quater) rembg has just pulled the CPU onnxruntime (latest) on top of onnxruntime-gpu:
REM   same module name, mixed files. Drop it and put the GPU build back at the lock pin
REM   (1.26.0, the last one built for CUDA 12.8, the CUDA of torch cu128).
if "!REQFILE!"=="requirements-lock.txt" (
    !RUNPY! -m pip uninstall -y onnxruntime >nul 2>&1
    !RUNPY! -m pip install --force-reinstall --no-deps "onnxruntime-gpu==1.26.0"
    if errorlevel 1 echo [WARN] onnxruntime-gpu reinstall failed -^> face detection, Face Swap and Remove BG may run on the CPU.
)
echo.

REM 6) Check that transformers exposes the model family (the Qwen3.5 encoder MOSS-Image reads)
!RUNPY! -c "from !CHECK_MODULE! import !CHECK_PIPE!; print('!CHECK_PIPE! OK')"
if errorlevel 1 (
    echo [ERROR] transformers does not contain !CHECK_PIPE!.
    exit /b 1
)
echo.

REM 7) Optional deps. The lock already contains them; in non-isolated mode the
REM    dedicated files are still the way in.
if "!FACESWAP!"=="1" if not "!REQFILE!"=="requirements-lock.txt" (
    echo Installing the FaceSwap deps ^(insightface + onnxruntime-gpu^)...
    !RUNPY! -m pip install -r requirements-faceswap.txt
    if errorlevel 1 echo [WARN] FaceSwap install failed ^(not blocking^). The feature stays off.
    echo Installing the extras ^(rembg for Remove BG^)...
    !RUNPY! -m pip install -r requirements-extra.txt
    if errorlevel 1 echo [WARN] extras install failed ^(not blocking^).
    echo.
)

REM 8) Model folders
for %%D in (upscale_models checkpoints loras faceswap) do if not exist "%%D" mkdir "%%D"
echo Folders ready: upscale_models (ESRGAN), checkpoints, loras, faceswap.
echo.

REM 9) Local config: copies config-sample.txt -> config.txt when absent
if not exist "config.txt" (
    if exist "config-sample.txt" (
        copy /Y "config-sample.txt" "config.txt" >nul
        echo config.txt created from config-sample.txt ^(edit it for your settings^).
    )
)
echo.

REM 10) The inswapper model (FaceSwap) - opt-in ^(528 MB, licence^): --faceswap-model
if "!FACESWAP_MODEL!"=="1" (
    if not exist "faceswap\inswapper_128.onnx" (
        echo Downloading the inswapper_128.onnx model ^(~528 MB^)...
        !RUNPY! -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx', 'faceswap/inswapper_128.onnx'); print('inswapper OK')"
    ) else (
        echo inswapper model already there.
    )
    echo.
)

echo === Install OK. Run run.bat ===
echo     Options: --shared ^(venv inheriting the global torch^)  --no-venv ^(current Python^)
echo              --no-faceswap ^(skip insightface^)  --faceswap-model ^(download inswapper^)
endlocal

; TreeAIBox - CloudCompare Python Plugin Installer (Windows)
; NSIS script for a no-admin, per-user installer.
;
; This installer does NOT write into Program Files. Instead it:
;   * builds an isolated virtual environment in %LOCALAPPDATA%\TreeAIBox\env
;     (created from CloudCompare's embedded Python so the version matches),
;   * installs the TreeAIBox package (the wheel bundled in this installer) and
;     its dependencies there, at the versions listed in constraints.txt,
;   * points CloudCompare at the venv by writing EnvType=Local + EnvPath in HKCU.
;
; CloudCompare's Python plugin then finds TreeAIBox by itself: the package
; declares a "cloudcompare.plugins" entry point, so no script path has to be
; written to the registry.
;
; Result: no UAC prompt, and because everything lives in the user profile (not
; inside CloudCompare), a CloudCompare upgrade cannot wipe or mismatch it. This
; also sidesteps recent CloudCompare builds whose embedded Python is uv-managed
; (PEP 668 "externally managed"), where pip-installing into it is refused - a
; venv created from that Python is not externally managed, so pip works normally.
;
; The EnvType/EnvPath semantics were taken from CloudCompare-PythonRuntime source
; (PythonRuntimeSettings.cpp / PythonConfig.cpp): EnvPath is the venv ROOT folder
; (the directory that contains pyvenv.cfg), and EnvType must be "Local".
;
; Build, from the repository root:
;     python -m pip wheel --no-deps -w dist .
;     makensis CloudCompare_Python_Plugin.nsi

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
!include "nsDialogs.nsh"

; The version is written down once, in pyproject.toml.
!searchparse /file "pyproject.toml" `version = "` VERSION `"`
!define WHEEL "treeaibox-${VERSION}-py3-none-any.whl"

Name "TreeAIBox Plugin for CloudCompare"
OutFile "TreeAIBox_Plugin_Installer.exe"
Unicode True

; No admin: install per-user, no UAC elevation.
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\TreeAIBox"

; Registry key CloudCompare's PythonRuntime reads (QSettings: CCCorp / CloudCompare).
!define CC_REG_KEY "SOFTWARE\CCCorp\CloudCompare:PythonRuntime.Settings"

Var CCPath          ; CloudCompare application folder (for embedded python + Qt)
Var PythonPath      ; CloudCompare's embedded python.exe (venv base)
Var PyBaseDir       ; folder containing the embedded python (has Lib\ and DLLs\)
Var VenvDir         ; the venv root we create
Var VenvPython      ; the venv's python.exe
Var CCPathText
Var CCPathFound
Var HasNvidiaGPU
Var QtVersion
Var IsInstalled     ; "1" if a previous TreeAIBox install was detected
Var ReinstallRadio
Var UninstallRadio

!define MUI_ABORTWARNING
!define MUI_ICON "treeaibox_logo.ico"
!define MUI_UNICON "treeaibox_logo.ico"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_BITMAP "treeaibox-header.bmp"
!define MUI_WELCOMEFINISHPAGE_BITMAP "treeaibox-welcome.bmp"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "LICENSE.txt"
Page custom ExistingInstallPage ExistingInstallPageLeave
Page custom CCPathSelection CCPathSelectionLeave
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

; Add/Remove Programs ("Apps & features") registration key.
!define ARP_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\TreeAIBox"

; ---- Convert backslashes to forward slashes --------------------------------
; CloudCompare stores EnvPath with forward slashes. Needed by the installer
; (to write it) and by the uninstaller (to recognise its own value).
!macro Func_ToForwardSlashes un
Function ${un}ToForwardSlashes
    Exch $R0
    Push $R1
    Push $R2
    StrCpy $R1 0
    ${un}tfs_loop:
        StrCpy $R2 $R0 1 $R1
        StrCmp $R2 "" ${un}tfs_done
        StrCmp $R2 "\" ${un}tfs_rep
        IntOp $R1 $R1 + 1
        Goto ${un}tfs_loop
    ${un}tfs_rep:
        StrCpy $R2 $R0 $R1
        IntOp $R1 $R1 + 1
        StrCpy $R0 "$R2/$R0" "" $R1
        Goto ${un}tfs_loop
    ${un}tfs_done:
        Pop $R2
        Pop $R1
        Exch $R0
FunctionEnd
!macroend
!insertmacro Func_ToForwardSlashes ""
!insertmacro Func_ToForwardSlashes "un."

; ---- Find CloudCompare (only to locate its embedded python + Qt) -----------
Function FindCloudCompare
    StrCpy $CCPathFound "0"

    ${If} ${FileExists} "$PROGRAMFILES64\CloudCompare\CloudCompare.exe"
        StrCpy $CCPath "$PROGRAMFILES64\CloudCompare"
        StrCpy $CCPathFound "1"
    ${ElseIf} ${FileExists} "$PROGRAMFILES\CloudCompare\CloudCompare.exe"
        StrCpy $CCPath "$PROGRAMFILES\CloudCompare"
        StrCpy $CCPathFound "1"
    ${ElseIf} ${FileExists} "C:\Program Files\CloudCompare\CloudCompare.exe"
        StrCpy $CCPath "C:\Program Files\CloudCompare"
        StrCpy $CCPathFound "1"
    ${EndIf}
FunctionEnd

Function .onInit
    StrCpy $CCPathFound "0"
    StrCpy $HasNvidiaGPU "0"

    ; GPU detection (chooses CUDA vs CPU torch).
    FileOpen $0 "$TEMP\check_nvidia.bat" w
    FileWrite $0 '@echo off$\r$\n'
    FileWrite $0 'wmic path win32_VideoController get name | findstr /i "NVIDIA" > nul$\r$\n'
    FileWrite $0 'if %ERRORLEVEL% EQU 0 (exit 0) else (exit 1)$\r$\n'
    FileClose $0
    nsExec::ExecToStack '"$TEMP\check_nvidia.bat"'
    Pop $0
    ${If} $0 == "0"
        StrCpy $HasNvidiaGPU "1"
    ${EndIf}
    Delete "$TEMP\check_nvidia.bat"

    Call FindCloudCompare

    ; --- Detect an existing TreeAIBox install (choice shown on its own page) -
    StrCpy $IsInstalled "0"
    ${If} ${FileExists} "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
        StrCpy $IsInstalled "1"
    ${EndIf}
FunctionEnd

; ---- "Already installed" page: clear, labelled radio choices ---------------
; Shown only when a previous install is detected. Replaces a vague Yes/No/Cancel
; message box so the buttons match the actions.
Function ExistingInstallPage
    ${If} $IsInstalled != "1"
        Abort   ; fresh install: skip this page entirely
    ${EndIf}
    !insertmacro MUI_HEADER_TEXT "TreeAIBox is already installed" "Choose what you want to do."
    nsDialogs::Create 1018
    Pop $0

    ${NSD_CreateLabel} 0 0 100% 24u "A previous TreeAIBox installation was found on this computer. Select an option below, then click Next:"
    Pop $0

    ${NSD_CreateRadioButton} 8u 34u 92% 12u "Reinstall / repair TreeAIBox (recommended)"
    Pop $ReinstallRadio
    ${NSD_CreateRadioButton} 8u 52u 92% 12u "Uninstall TreeAIBox"
    Pop $UninstallRadio
    ${NSD_SetState} $ReinstallRadio ${BST_CHECKED}

    nsDialogs::Show
FunctionEnd

Function ExistingInstallPageLeave
    ${NSD_GetState} $UninstallRadio $0
    ${If} $0 == ${BST_CHECKED}
        ; Run the uninstaller from a temp copy so it can also delete the original
        ; Uninstall.exe in %LOCALAPPDATA% (a running exe can't delete itself).
        DetailPrint "Uninstalling TreeAIBox..."
        CopyFiles /SILENT "$LOCALAPPDATA\TreeAIBox\Uninstall.exe" "$TEMP\TreeAIBox_unin.exe"
        ExecWait '"$TEMP\TreeAIBox_unin.exe" _?=$LOCALAPPDATA\TreeAIBox'
        Delete "$TEMP\TreeAIBox_unin.exe"
        Quit
    ${EndIf}
    ; Reinstall / repair: continue into the normal (idempotent) install flow.
FunctionEnd

; ---- CloudCompare location page --------------------------------------------
Function CCPathSelection
    !insertmacro MUI_HEADER_TEXT "CloudCompare Location" "Confirm where CloudCompare is installed."
    nsDialogs::Create 1018
    Pop $0

    ${NSD_CreateLabel} 0 0 100% 24u "TreeAIBox will create its own environment in your user folder (no admin needed). Select your CloudCompare installation so the environment matches its Python:"
    Pop $0

    ${NSD_CreateText} 0 30u 70% 12u $CCPath
    Pop $CCPathText
    ${NSD_CreateBrowseButton} 72% 30u 28% 12u "Browse..."
    Pop $0
    ${NSD_OnClick} $0 CCPathBrowse

    ${If} $CCPathFound == "1"
        ${NSD_CreateLabel} 0 50u 100% 12u "CloudCompare found at: $CCPath"
    ${Else}
        ${NSD_CreateLabel} 0 50u 100% 12u "CloudCompare not found automatically. Please select it manually."
    ${EndIf}
    Pop $0

    ${If} $HasNvidiaGPU == "1"
        ${NSD_CreateLabel} 0 70u 100% 24u "NVIDIA GPU detected: the CUDA build of PyTorch will be installed."
    ${Else}
        ${NSD_CreateLabel} 0 70u 100% 24u "No NVIDIA GPU detected: the CPU build of PyTorch will be installed (slower)."
    ${EndIf}
    Pop $0

    nsDialogs::Show
FunctionEnd

Function CCPathBrowse
    ${NSD_GetText} $CCPathText $0
    nsDialogs::SelectFolderDialog "Select CloudCompare Folder" $0
    Pop $0
    ${If} $0 != error
        StrCpy $CCPath $0
        ${NSD_SetText} $CCPathText $0
    ${EndIf}
FunctionEnd

Function CCPathSelectionLeave
    ${NSD_GetText} $CCPathText $CCPath

    IfFileExists "$CCPath\CloudCompare.exe" +3 0
    MessageBox MB_ICONEXCLAMATION|MB_OK "CloudCompare.exe not found in the selected folder."
    Abort

    StrCpy $PythonPath "$CCPath\plugins\Python\python.exe"
    IfFileExists "$PythonPath" +3 0
    MessageBox MB_ICONEXCLAMATION|MB_OK "CloudCompare's embedded Python was not found at:$\r$\n$PythonPath$\r$\n$\r$\nMake sure the Python plugin is installed with CloudCompare."
    Abort
FunctionEnd

; ---- Detect CloudCompare's exact Qt version (pin PySide6 to it) ------------
; PySide6 X.Y.Z bundles Qt X.Y.Z, so we read the full major.minor.patch from
; Qt6Core.dll and install that exact PySide6 release.
Function DetectQtVersion
    Push $R0
    Push $R1
    Push $R2
    Push $R3
    StrCpy $QtVersion ""
    IfFileExists "$CCPath\Qt6Core.dll" 0 QtFallback
    GetDLLVersion "$CCPath\Qt6Core.dll" $R0 $R1
    ; $R0 high dword = (major<<16)|minor ; $R1 low dword = (patch<<16)|build
    IntOp $R2 $R0 >> 16          ; major
    IntOp $R3 $R0 & 0x0000FFFF   ; minor
    IntOp $R0 $R1 >> 16          ; patch
    ${If} $R2 == ""
        Goto QtFallback
    ${EndIf}
    StrCpy $QtVersion "$R2.$R3.$R0"
    DetailPrint "CloudCompare Qt detected: $QtVersion (pinning PySide6 to $QtVersion)"
    Goto QtDone
    QtFallback:
    StrCpy $QtVersion "6.8.3"
    DetailPrint "Could not read Qt6Core.dll version; using fallback PySide6 $QtVersion"
    QtDone:
    Pop $R3
    Pop $R2
    Pop $R1
    Pop $R0
FunctionEnd

Section "Install TreeAIBox (user)" SecInstall
    StrCpy $VenvDir "$LOCALAPPDATA\TreeAIBox\env"
    StrCpy $VenvPython "$VenvDir\Scripts\python.exe"

    Call DetectQtVersion

    ; --- Unpack what pip needs: the TreeAIBox wheel and the version list -----
    InitPluginsDir
    SetOutPath "$PLUGINSDIR"
    File "constraints.txt"
    File "dist\${WHEEL}"

    CreateDirectory "$LOCALAPPDATA\TreeAIBox"
    SetOutPath "$LOCALAPPDATA\TreeAIBox"
    File "LICENSE.txt"

    ; --- Build the virtual environment from CloudCompare's embedded Python ---
    DetailPrint "Creating virtual environment at $VenvDir ..."

    ; Folder holding CloudCompare's embedded python (its Lib\ and DLLs\).
    ${GetParent} "$PythonPath" $PyBaseDir

    FileOpen $0 "$TEMP\treeaibox_install.bat" w
    FileWrite $0 '@echo off$\r$\n'
    FileWrite $0 'if not exist "$VenvPython" ("$PythonPath" -m venv "$VenvDir")$\r$\n'
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'

    ; Make the venv self-contained: copy the embedded interpreter's standard
    ; library (Lib\, EXCLUDING site-packages) and DLLs\ into the venv.
    ; CloudCompare sets PYTHONHOME to the venv root and loads the stdlib from
    ; <venv>\Lib with its own interpreter; a normal Windows venv lacks the stdlib
    ; there, causing "Failed to initialize Python codec of the filesystem
    ; encoding" (CloudCompare issue #2093). We must NOT copy the base
    ; site-packages (it holds CloudCompare's own/old packages) or it would
    ; pollute the venv's isolated site-packages -- hence the xcopy exclude file.
    FileWrite $0 'echo Making the environment self-contained...$\r$\n'
    FileWrite $0 '> "$TEMP\taibox_xcopy_exclude.txt" echo \site-packages\$\r$\n'
    FileWrite $0 'if not exist "$VenvDir\Lib\encodings" (xcopy /E /I /Q /Y /EXCLUDE:$TEMP\taibox_xcopy_exclude.txt "$PyBaseDir\Lib" "$VenvDir\Lib" >nul)$\r$\n'
    FileWrite $0 'if exist "$PyBaseDir\DLLs" (xcopy /E /I /Q /Y "$PyBaseDir\DLLs" "$VenvDir\DLLs" >nul)$\r$\n'
    FileWrite $0 'del "$TEMP\taibox_xcopy_exclude.txt" >nul 2>&1$\r$\n'

    FileWrite $0 '"$VenvPython" -m pip install --upgrade pip$\r$\n'

    ; PyTorch (CUDA or CPU build), at the version constraints.txt names.
    ; --force-reinstall keeps a re-run self-repairing; --no-deps takes only
    ; these two wheels from the PyTorch index, everything else comes from PyPI.
    ${If} $HasNvidiaGPU == "1"
        FileWrite $0 'echo Installing CUDA PyTorch...$\r$\n'
        FileWrite $0 '"$VenvPython" -m pip install --force-reinstall --no-deps -c "$PLUGINSDIR\constraints.txt" torch torchvision --index-url https://download.pytorch.org/whl/cu121$\r$\n'
    ${Else}
        FileWrite $0 'echo Installing CPU PyTorch...$\r$\n'
        FileWrite $0 '"$VenvPython" -m pip install --force-reinstall --no-deps -c "$PLUGINSDIR\constraints.txt" torch torchvision --index-url https://download.pytorch.org/whl/cpu$\r$\n'
    ${EndIf}
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'

    ; The plugin itself. --force-reinstall --no-deps always lays down the code
    ; from this installer, even when the same version is already present.
    FileWrite $0 'echo Installing TreeAIBox ${VERSION} ...$\r$\n'
    FileWrite $0 '"$VenvPython" -m pip install --force-reinstall --no-deps "$PLUGINSDIR\${WHEEL}"$\r$\n'
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'

    ; Its dependencies, plus PySide6 pinned to CloudCompare's exact Qt version
    ; (PySide6 X.Y.Z = Qt X.Y.Z). No --force-reinstall here: that would replace
    ; the PyTorch build chosen above with the default one from PyPI.
    FileWrite $0 'echo Installing dependencies and PySide6 for Qt $QtVersion ...$\r$\n'
    FileWrite $0 '"$VenvPython" -m pip install -c "$PLUGINSDIR\constraints.txt" "PySide6==$QtVersion" "$PLUGINSDIR\${WHEEL}[gui,cli]"$\r$\n'
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'
    FileClose $0

    DetailPrint "Installing Python packages (this can take several minutes)..."
    nsExec::ExecToLog '"$TEMP\treeaibox_install.bat"'
    Pop $0
    Delete "$TEMP\treeaibox_install.bat"
    ${If} $0 != "0"
        MessageBox MB_ICONEXCLAMATION|MB_OK "Failed to install Python packages (exit code $0). See the log above."
        Abort
    ${EndIf}

    ; --- Remove the loose-script layout of earlier versions ------------------
    ; They registered Plugins\TreeAIBox\TreeAIBox.py with CloudCompare. Once the
    ; file is gone CloudCompare skips that entry and drops it the next time it
    ; saves its settings, so the registry list needs no editing here.
    RMDir /r "$LOCALAPPDATA\TreeAIBox\Plugins"

    ; --- Point CloudCompare at the venv (HKCU) ------------------------------
    DetailPrint "Configuring CloudCompare to use the TreeAIBox environment..."

    ; EnvType must be "Local" and EnvPath is the venv ROOT (contains pyvenv.cfg).
    Push "$VenvDir"
    Call ToForwardSlashes
    Pop $R3
    WriteRegStr HKCU "${CC_REG_KEY}" "EnvType" "Local"
    WriteRegStr HKCU "${CC_REG_KEY}" "EnvPath" "$R3"
    DetailPrint "EnvType=Local, EnvPath=$R3"

    ; Uninstaller (per-user) + "Apps & features" registration.
    WriteUninstaller "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayName"     "TreeAIBox Plugin for CloudCompare"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayVersion"  "${VERSION}"
    WriteRegStr   HKCU "${ARP_KEY}" "Publisher"       "Natural Resources Canada"
    WriteRegStr   HKCU "${ARP_KEY}" "UninstallString" '"$LOCALAPPDATA\TreeAIBox\Uninstall.exe"'
    WriteRegStr   HKCU "${ARP_KEY}" "InstallLocation" "$LOCALAPPDATA\TreeAIBox"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayIcon"     "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
    WriteRegDWORD HKCU "${ARP_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${ARP_KEY}" "NoRepair" 1

    DetailPrint "Installation complete. Restart CloudCompare; TreeAIBox is in the Python plugin's Plugins menu."
SectionEnd

Section "Uninstall"
    DetailPrint "Removing TreeAIBox..."

    ; --- Clear EnvType/EnvPath only if they still point at OUR venv ----------
    ; (Don't clobber a different environment the user may have selected since.)
    Push "$LOCALAPPDATA\TreeAIBox\env"
    Call un.ToForwardSlashes
    Pop $R2
    ReadRegStr $R3 HKCU "${CC_REG_KEY}" "EnvPath"
    ${If} $R3 == "$R2"
        DeleteRegValue HKCU "${CC_REG_KEY}" "EnvType"
        DeleteRegValue HKCU "${CC_REG_KEY}" "EnvPath"
        DetailPrint "Reset CloudCompare to its embedded Python."
    ${Else}
        DetailPrint "EnvPath points elsewhere ($R3); leaving it unchanged."
    ${EndIf}

    ; --- Remove the environment (the plugin lives inside it) -----------------
    RMDir /r "$LOCALAPPDATA\TreeAIBox\env"
    RMDir /r "$LOCALAPPDATA\TreeAIBox\Plugins"   ; loose-script layout of earlier versions
    Delete "$LOCALAPPDATA\TreeAIBox\LICENSE.txt"

    ; --- Remove Add/Remove Programs entry + uninstaller ---------------------
    DeleteRegKey HKCU "${ARP_KEY}"
    Delete "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
    RMDir "$LOCALAPPDATA\TreeAIBox"   ; only removed if empty (keeps user logs if any)

    DetailPrint "TreeAIBox removed. Restart CloudCompare to apply."
SectionEnd

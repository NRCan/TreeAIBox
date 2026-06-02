; TreeAIBox - CloudCompare Python Plugin Installer (Windows)
; NSIS script for a no-admin, per-user installer.
;
; This installer does NOT write into Program Files. Instead it:
;   * builds an isolated virtual environment in %LOCALAPPDATA%\TreeAIBox\env
;     (created from CloudCompare's embedded Python so the version matches),
;   * installs all dependencies there,
;   * copies the plugin files to %LOCALAPPDATA%\TreeAIBox\Plugins\TreeAIBox,
;   * points CloudCompare at the venv by writing EnvType=Local + EnvPath in HKCU,
;   * registers the plugin script via RegisterListPath in HKCU.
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

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
!include "nsDialogs.nsh"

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
Var PluginDir       ; where plugin files are copied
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

; ---- StrContains (used to dedupe RegisterListPath) -------------------------
!macro StrContains ResultVar String SubString
  Push `${String}`
  Push `${SubString}`
  Call StrContains
  Pop `${ResultVar}`
!macroend
!define StrContains "!insertmacro StrContains"

Function StrContains
  Exch $R1
  Exch
  Exch $R2
  Push $R3
  Push $R4
  Push $R5
  StrLen $R3 $R1
  StrCpy $R4 0
  loop:
    StrCpy $R5 $R2 $R3 $R4
    StrCmp $R5 $R1 done
    StrCmp $R5 "" done
    IntOp $R4 $R4 + 1
    Goto loop
  done:
    StrCmp $R5 "" notFound
    StrCpy $R0 $R4
    Goto return
  notFound:
    StrCpy $R0 -1
  return:
    Pop $R5
    Pop $R4
    Pop $R3
    Pop $R1
    Exch $R0
    Exch
    Pop $R2
FunctionEnd

; ---- Convert backslashes to forward slashes --------------------------------
Function ConvertToForwardSlashes
    Exch $R0
    Push $R1
    Push $R2
    StrCpy $R1 0
    loop:
        StrCpy $R2 $R0 1 $R1
        StrCmp $R2 "" done
        StrCmp $R2 "\" replaceChar
        IntOp $R1 $R1 + 1
        Goto loop
    replaceChar:
        StrCpy $R2 $R0 $R1
        IntOp $R1 $R1 + 1
        StrCpy $R0 "$R2/$R0" "" $R1
        Goto loop
    done:
        Pop $R2
        Pop $R1
        Exch $R0
FunctionEnd

; ---- StrRep: replace all occurrences of $subString in $string with $repl -----
; Used (in the uninstaller) to surgically drop the TreeAIBox entry from the
; ;-separated RegisterListPath without disturbing other registered scripts.
!macro Func_StrRep un
Function ${un}StrRep
  Exch $R2 ; replacement
  Exch 1
  Exch $R1 ; substring to find
  Exch 2
  Exch $R0 ; source string
  Push $R3
  Push $R4
  Push $R5
  Push $R6
  StrLen $R3 $R1
  StrCpy $R4 0
  StrCpy $R5 ""
  ${un}StrRep_loop:
    StrCpy $R6 $R0 $R3 $R4
    StrCmp $R6 "" ${un}StrRep_done
    StrCmp $R6 $R1 ${un}StrRep_found
    StrCpy $R6 $R0 1 $R4
    StrCpy $R5 "$R5$R6"
    IntOp $R4 $R4 + 1
    Goto ${un}StrRep_loop
  ${un}StrRep_found:
    StrCpy $R5 "$R5$R2"
    IntOp $R4 $R4 + $R3
    Goto ${un}StrRep_loop
  ${un}StrRep_done:
    StrCpy $R0 $R5
    Pop $R6
    Pop $R5
    Pop $R4
    Pop $R3
    Pop $R1
    Pop $R2
    Exch $R0
FunctionEnd
!macroend
!insertmacro Func_StrRep "un."

!macro Func_ConvFS un
Function ${un}ConvertToForwardSlashes2
    Exch $R0
    Push $R1
    Push $R2
    StrCpy $R1 0
    ${un}cfs_loop:
        StrCpy $R2 $R0 1 $R1
        StrCmp $R2 "" ${un}cfs_done
        StrCmp $R2 "\" ${un}cfs_rep
        IntOp $R1 $R1 + 1
        Goto ${un}cfs_loop
    ${un}cfs_rep:
        StrCpy $R2 $R0 $R1
        IntOp $R1 $R1 + 1
        StrCpy $R0 "$R2/$R0" "" $R1
        Goto ${un}cfs_loop
    ${un}cfs_done:
        Pop $R2
        Pop $R1
        Exch $R0
FunctionEnd
!macroend
!insertmacro Func_ConvFS "un."

; ---- Find CloudCompare (only to locate its embedded python + Qt) -----------
Function FindCloudCompare
    StrCpy $CCPathFound "0"

    ; Prefer the env CloudCompare already used (registry), then standard paths.
    ReadRegStr $0 HKCU "${CC_REG_KEY}" "EnvPath"
    ; EnvPath may already point at a venv (ours); don't rely on it for the base.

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
    ${If} ${FileExists} "$LOCALAPPDATA\TreeAIBox\Plugins\TreeAIBox\TreeAIBox.py"
        StrCpy $IsInstalled "1"
    ${ElseIf} ${FileExists} "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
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
    StrCpy $PluginDir "$LOCALAPPDATA\TreeAIBox\Plugins\TreeAIBox"

    Call DetectQtVersion

    ; --- Build the virtual environment from CloudCompare's embedded Python ---
    DetailPrint "Creating virtual environment at $VenvDir ..."
    CreateDirectory "$LOCALAPPDATA\TreeAIBox"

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

    ; PyTorch (CUDA or CPU). --force-reinstall keeps a re-run self-repairing.
    ${If} $HasNvidiaGPU == "1"
        FileWrite $0 'echo Installing CUDA PyTorch...$\r$\n'
        FileWrite $0 '"$VenvPython" -m pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121$\r$\n'
    ${Else}
        FileWrite $0 'echo Installing CPU PyTorch...$\r$\n'
        FileWrite $0 '"$VenvPython" -m pip install --force-reinstall torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu$\r$\n'
    ${EndIf}
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'

    ; PySide6 pinned to CloudCompare's exact Qt version (PySide6 X.Y.Z = Qt X.Y.Z).
    ; PySide6-Addons provides QtSvgWidgets used by the network-diagram view.
    FileWrite $0 'echo Installing PySide6 matched to Qt $QtVersion ...$\r$\n'
    FileWrite $0 '"$VenvPython" -m pip install --force-reinstall "PySide6==$QtVersion" "PySide6-Addons==$QtVersion"$\r$\n'
    FileWrite $0 'if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%$\r$\n'

    FileWrite $0 'echo Installing other packages...$\r$\n'
    FileWrite $0 '"$VenvPython" -m pip install --force-reinstall requests==2.32.4 numpy==1.26.4 numpy_indexed==0.3.7 numpy_groupies==0.11.3 timm==1.0.15 cut_pursuit_py==1.0.12 circle_fit==0.2.1 scikit-learn==1.6.1 scikit-image==0.25.2$\r$\n'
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

    ; --- Copy plugin files into the user folder -----------------------------
    DetailPrint "Copying plugin files to $PluginDir ..."
    RMDir /r "$PluginDir"
    CreateDirectory "$PluginDir"
    SetOutPath "$PluginDir"
    SetOverwrite on
    File /oname=TreeAIBox.py "TreeAIBox.py"
    File /oname=model_zoo.json "model_zoo.json"
    File /oname=dl_visualization.svg "dl_visualization.svg"
    File /oname=dl_visualization_qt.svg "dl_visualization_qt.svg"
    File /oname=LICENSE.txt "LICENSE.txt"

    CreateDirectory "$PluginDir\img"
    SetOutPath "$PluginDir\img"
    File /nonfatal "img\*.png"
    File /nonfatal "img\*.jpg"
    File /nonfatal "img\*.svg"

    CreateDirectory "$PluginDir\modules\filter"
    SetOutPath "$PluginDir\modules\filter"
    File /nonfatal "modules\filter\*.py"
    File /nonfatal "modules\filter\*.json"

    CreateDirectory "$PluginDir\modules\qsm"
    SetOutPath "$PluginDir\modules\qsm"
    File /nonfatal "modules\qsm\*.py"

    CreateDirectory "$PluginDir\modules\treeisonet"
    SetOutPath "$PluginDir\modules\treeisonet"
    File /nonfatal "modules\treeisonet\*.py"
    File /nonfatal "modules\treeisonet\*.json"
    SetOverwrite ifnewer

    ; --- Point CloudCompare at the venv + register the plugin (HKCU) --------
    DetailPrint "Configuring CloudCompare to use the TreeAIBox environment..."

    ; EnvType must be "Local" and EnvPath is the venv ROOT (contains pyvenv.cfg).
    Push "$VenvDir"
    Call ConvertToForwardSlashes
    Pop $R3
    WriteRegStr HKCU "${CC_REG_KEY}" "EnvType" "Local"
    WriteRegStr HKCU "${CC_REG_KEY}" "EnvPath" "$R3"
    DetailPrint "EnvType=Local, EnvPath=$R3"

    ; Register the plugin script (append, de-duplicated).
    Push "$PluginDir\TreeAIBox.py"
    Call ConvertToForwardSlashes
    Pop $R0
    ReadRegStr $R1 HKCU "${CC_REG_KEY}" "RegisterListPath"
    ${If} $R1 == ""
        WriteRegStr HKCU "${CC_REG_KEY}" "RegisterListPath" "$R0"
    ${Else}
        ${StrContains} $R2 "$R0" "$R1"
        ${If} $R2 == "-1"
            StrCpy $R1 "$R1;$R0"
            WriteRegStr HKCU "${CC_REG_KEY}" "RegisterListPath" "$R1"
        ${EndIf}
    ${EndIf}
    DetailPrint "Registered: $R0"

    ; Uninstaller (per-user) + "Apps & features" registration.
    WriteUninstaller "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayName"     "TreeAIBox Plugin for CloudCompare"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayVersion"  "1.1"
    WriteRegStr   HKCU "${ARP_KEY}" "Publisher"       "Natural Resources Canada"
    WriteRegStr   HKCU "${ARP_KEY}" "UninstallString" '"$LOCALAPPDATA\TreeAIBox\Uninstall.exe"'
    WriteRegStr   HKCU "${ARP_KEY}" "InstallLocation" "$LOCALAPPDATA\TreeAIBox"
    WriteRegStr   HKCU "${ARP_KEY}" "DisplayIcon"     "$PluginDir\..\..\Uninstall.exe"
    WriteRegDWORD HKCU "${ARP_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${ARP_KEY}" "NoRepair" 1

    DetailPrint "Installation complete. Restart CloudCompare and launch TreeAIBox."
SectionEnd

Section "Uninstall"
    DetailPrint "Removing TreeAIBox..."

    ; --- Surgically drop the TreeAIBox entry from RegisterListPath -----------
    ; The list is ;-separated; remove only our entry, keep any others intact.
    Push "$LOCALAPPDATA\TreeAIBox\Plugins\TreeAIBox\TreeAIBox.py"
    Call un.ConvertToForwardSlashes2
    Pop $R0
    ReadRegStr $R1 HKCU "${CC_REG_KEY}" "RegisterListPath"
    ${If} $R1 != ""
        ; Try both "entry;" and ";entry" and bare "entry" forms.
        Push $R1
        Push "$R0;"
        Push ""
        Call un.StrRep
        Pop $R1
        Push $R1
        Push ";$R0"
        Push ""
        Call un.StrRep
        Pop $R1
        Push $R1
        Push "$R0"
        Push ""
        Call un.StrRep
        Pop $R1
        WriteRegStr HKCU "${CC_REG_KEY}" "RegisterListPath" "$R1"
        DetailPrint "Unregistered TreeAIBox script."
    ${EndIf}

    ; --- Clear EnvType/EnvPath only if they still point at OUR venv ----------
    ; (Don't clobber a different environment the user may have selected since.)
    Push "$LOCALAPPDATA\TreeAIBox\env"
    Call un.ConvertToForwardSlashes2
    Pop $R2
    ReadRegStr $R3 HKCU "${CC_REG_KEY}" "EnvPath"
    ${If} $R3 == "$R2"
        DeleteRegValue HKCU "${CC_REG_KEY}" "EnvType"
        DeleteRegValue HKCU "${CC_REG_KEY}" "EnvPath"
        DetailPrint "Reset CloudCompare to its embedded Python."
    ${Else}
        DetailPrint "EnvPath points elsewhere ($R3); leaving it unchanged."
    ${EndIf}

    ; --- Remove files + environment -----------------------------------------
    RMDir /r "$LOCALAPPDATA\TreeAIBox\Plugins\TreeAIBox"
    RMDir /r "$LOCALAPPDATA\TreeAIBox\env"

    ; --- Remove Add/Remove Programs entry + uninstaller ---------------------
    DeleteRegKey HKCU "${ARP_KEY}"
    Delete "$LOCALAPPDATA\TreeAIBox\Uninstall.exe"
    RMDir "$LOCALAPPDATA\TreeAIBox\Plugins"
    RMDir "$LOCALAPPDATA\TreeAIBox"   ; only removed if empty (keeps user logs if any)

    DetailPrint "TreeAIBox removed. Restart CloudCompare to apply."
SectionEnd

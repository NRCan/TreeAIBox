; TreeAIBox - CloudCompare Python Plugin Installer (Windows)
; NSIS script for a no-admin, per-user installer.
;
; This installer does NOT write into Program Files. It unpacks install.py, the
; TreeAIBox wheel and constraints.txt, and runs install.py with CloudCompare's
; own Python. install.py (the same script macOS, Linux and developers use):
;   * reads the Python version of the CloudCompare that was found or chosen,
;   * builds an isolated virtual environment in %LOCALAPPDATA%\TreeAIBox\env
;     from that Python (anew, when an existing one was built for another version),
;   * installs the PyTorch build that exists for that Python and that the NVIDIA
;     driver supports (the CPU build otherwise), the TreeAIBox package and its
;     dependencies at the versions listed in constraints.txt, and the PySide6
;     release of CloudCompare's Qt version,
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
Var VenvDir         ; the venv root we create
Var CCPathText
Var CCPathFound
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
; CloudCompare stores EnvPath with forward slashes. Needed by the uninstaller
; to recognise its own value.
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
    Call FindCloudCompare

    ; A CloudCompare folder given on the command line (for unattended installs):
    ;     TreeAIBox_Plugin_Installer.exe /S /CC=D:\Apps\CloudCompare
    ${GetParameters} $0
    ClearErrors
    ${GetOptions} $0 "/CC=" $1
    ${IfNot} ${Errors}
        StrCpy $CCPath $1
    ${EndIf}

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

    ${NSD_CreateLabel} 0 70u 100% 36u "The installer reads the Python version of this CloudCompare and installs the matching packages: the PyTorch build for an NVIDIA GPU when its driver supports one, otherwise the CPU build."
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

Section "Install TreeAIBox (user)" SecInstall
    StrCpy $VenvDir "$LOCALAPPDATA\TreeAIBox\env"
    ; Also set here, for an unattended install that shows no page.
    StrCpy $PythonPath "$CCPath\plugins\Python\python.exe"
    ${IfNot} ${FileExists} "$PythonPath"
        MessageBox MB_ICONEXCLAMATION|MB_OK "CloudCompare's embedded Python was not found at:$\r$\n$PythonPath" /SD IDOK
        SetErrorLevel 2
        Abort
    ${EndIf}

    ; --- Unpack what the install needs ---------------------------------------
    InitPluginsDir
    SetOutPath "$PLUGINSDIR"
    File "install.py"
    File "constraints.txt"
    File "dist\${WHEEL}"

    CreateDirectory "$LOCALAPPDATA\TreeAIBox"
    SetOutPath "$LOCALAPPDATA\TreeAIBox"
    File "LICENSE.txt"

    ; --- Build the environment and install the packages ----------------------
    ; install.py does all of it, run by CloudCompare's own Python (see the top of
    ; this file). -u shows its lines as they are printed.
    DetailPrint "Installing TreeAIBox ${VERSION} (this can take several minutes)..."
    nsExec::ExecToLog '"$PythonPath" -u "$PLUGINSDIR\install.py" --cc-python "$PythonPath" --env "$VenvDir" --wheel "$PLUGINSDIR\${WHEEL}"'
    Pop $0
    ${If} $0 != "0"
        MessageBox MB_ICONEXCLAMATION|MB_OK "The installation did not finish (exit code $0). See the log above." /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}

    ; --- Remove the loose-script layout of earlier versions ------------------
    ; They registered Plugins\TreeAIBox\TreeAIBox.py with CloudCompare. Once the
    ; file is gone CloudCompare skips that entry and drops it the next time it
    ; saves its settings, so the registry list needs no editing here.
    RMDir /r "$LOCALAPPDATA\TreeAIBox\Plugins"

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

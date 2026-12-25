; Custom NSIS Installer Hook for RF Filter Designer
; Adds a dedicated "Projects Directory" chooser page during installation so user projects
; are saved in a visible, user-chosen folder (defaulting to Documents\RF Filter Designer)
; instead of a hidden AppData subfolder.

Var RfProjectsDir
Var RfProjectsDirDialog
Var RfProjectsDirLabel
Var RfProjectsDirInput
Var RfProjectsDirBrowseBtn
Var RfProjectsDirHint

!macro NSIS_HOOK_PREFINISHPAGE
  Page custom RfProjectsDirPageCreate RfProjectsDirPageLeave

  Function RfSaveProjectsDir
    ${If} $RfProjectsDir == ""
      StrCpy $RfProjectsDir "$DOCUMENTS\RF Filter Designer"
    ${EndIf}
    CreateDirectory "$RfProjectsDir"
    WriteRegStr HKCU "Software\RF Filter Designer" "ProjectsDir" "$RfProjectsDir"

    CreateDirectory "$LOCALAPPDATA\com.rffilterdesigner.desktop"
    ClearErrors
    FileOpen $0 "$LOCALAPPDATA\com.rffilterdesigner.desktop\projects_dir.txt" w
    ${IfNot} ${Errors}
      FileWriteUTF16LE $0 "$RfProjectsDir"
      FileClose $0
    ${EndIf}
  FunctionEnd

  Function RfProjectsDirBrowse
    ${NSD_GetText} $RfProjectsDirInput $0
    ${If} $0 == ""
      StrCpy $0 "$DOCUMENTS"
    ${EndIf}
    nsDialogs::SelectFolderDialog "请选择滤波器工程文件默认保存目录" "$0"
    Pop $1
    ${If} $1 != "error"
      ${If} $1 != ""
        StrCpy $RfProjectsDir $1
        ${NSD_SetText} $RfProjectsDirInput $RfProjectsDir
      ${EndIf}
    ${EndIf}
  FunctionEnd

  Function RfProjectsDirPageCreate
    ; Skip interactive page during silent or passive (/P) installations
    IfSilent 0 +2
      Abort
    ${If} $PassiveMode == 1
      Abort
    ${EndIf}

    ReadRegStr $RfProjectsDir HKCU "Software\RF Filter Designer" "ProjectsDir"
    ${If} $RfProjectsDir == ""
      StrCpy $RfProjectsDir "$DOCUMENTS\RF Filter Designer"
    ${EndIf}

    !insertmacro MUI_HEADER_TEXT "选择工程文件保存目录" "以后保存的滤波器工程与版本快照将默认存放在此文件夹中。"

    nsDialogs::Create 1018
    Pop $RfProjectsDirDialog
    ${If} $RfProjectsDirDialog == error
      Abort
    ${EndIf}

    ${NSD_CreateLabel} 0 8u 100% 28u "请设置您的滤波器工程工作区文件夹（结构文件、仿真数据与版本快照将默认保存在这里，卸载或升级软件不会删除您的工程）："
    Pop $RfProjectsDirLabel

    ${NSD_CreateText} 0 44u 78% 14u "$RfProjectsDir"
    Pop $RfProjectsDirInput

    ${NSD_CreateBrowseButton} 80% 43u 20% 16u "浏览(&B)..."
    Pop $RfProjectsDirBrowseBtn
    ${NSD_OnClick} $RfProjectsDirBrowseBtn RfProjectsDirBrowse

    ${NSD_CreateLabel} 0 70u 100% 28u "提示：安装完成后，您仍可随时在软件右上角「工程工作区」中一键打开此文件夹或更换工程保存位置。"
    Pop $RfProjectsDirHint

    nsDialogs::Show
  FunctionEnd

  Function RfProjectsDirPageLeave
    ${NSD_GetText} $RfProjectsDirInput $RfProjectsDir
    Call RfSaveProjectsDir
  FunctionEnd
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ; Ensure a visible default ProjectsDir exists even in silent/passive installations
  ReadRegStr $RfProjectsDir HKCU "Software\RF Filter Designer" "ProjectsDir"
  ${If} $RfProjectsDir == ""
    StrCpy $RfProjectsDir "$DOCUMENTS\RF Filter Designer"
    CreateDirectory "$RfProjectsDir"
    WriteRegStr HKCU "Software\RF Filter Designer" "ProjectsDir" "$RfProjectsDir"
    CreateDirectory "$LOCALAPPDATA\com.rffilterdesigner.desktop"
    ClearErrors
    FileOpen $0 "$LOCALAPPDATA\com.rffilterdesigner.desktop\projects_dir.txt" w
    ${IfNot} ${Errors}
      FileWriteUTF16LE $0 "$RfProjectsDir"
      FileClose $0
    ${EndIf}
  ${EndIf}
!macroend

; Inno Setup script for the Topolux installer on Windows.
;
;   iscc /DAppVersion=1.4.0 /DSourceDir=..\..\dist\topolux packaging\windows\topolux.iss
;
; Installs for the current user without administrator rights (an administrator
; can still pick "all users"), adds Topolux to the Start menu, and optionally a
; desktop shortcut and the "topolux" command on the PATH.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\topolux"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{7C4E2B1A-5D3F-4E8B-9A61-2F0C7D3B9E54}
AppName=Topolux
AppVersion={#AppVersion}
AppVerName=Topolux {#AppVersion}
AppPublisher=The Topolux Authors
AppPublisherURL=https://github.com/Topolux/topolux
AppSupportURL=https://github.com/Topolux/topolux/issues
DefaultDirName={autopf}\Topolux
DefaultGroupName=Topolux
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\..\LICENSE
SetupIconFile=..\..\build\icons\topolux.ico
UninstallDisplayIcon={app}\topolux-gui.exe
OutputDir={#OutputDir}
OutputBaseFilename=Topolux-{#AppVersion}-Windows-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
CloseApplications=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "tr"; MessagesFile: "compiler:Languages\Turkish.isl"

[CustomMessages]
en.AddToPath=Add the "topolux" command to the PATH (for the command line)
tr.AddToPath="topolux" komutunu PATH'e ekle (komut satırı için)
en.LaunchApp=Start Topolux
tr.LaunchApp=Topolux'u başlat

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "{cm:AddToPath}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Topolux"; Filename: "{app}\topolux-gui.exe"
Name: "{group}\{cm:UninstallProgram,Topolux}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Topolux"; Filename: "{app}\topolux-gui.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\topolux-gui.exe"; Description: "{cm:LaunchApp}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UserEnv = 'Environment';
  SystemEnv = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

function EnvRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

function EnvKey: String;
begin
  if IsAdminInstallMode then Result := SystemEnv else Result := UserEnv;
end;

procedure AddToPath(Dir: String);
var
  Paths: String;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then Paths := '';
  if Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';') > 0 then exit;
  if (Paths <> '') and (Copy(Paths, Length(Paths), 1) <> ';') then Paths := Paths + ';';
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths + Dir);
end;

procedure RemoveFromPath(Dir: String);
var
  Paths: String;
  P: Integer;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then exit;
  P := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';');
  if P = 0 then exit;
  { P is where Dir starts in Paths: the padded string has one extra ';' in front }
  Delete(Paths, P, Length(Dir));
  StringChangeEx(Paths, ';;', ';', True);
  if (Length(Paths) > 0) and (Paths[1] = ';') then Delete(Paths, 1, 1);
  if (Length(Paths) > 0) and (Paths[Length(Paths)] = ';') then Delete(Paths, Length(Paths), 1);
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddToPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveFromPath(ExpandConstant('{app}'));
end;

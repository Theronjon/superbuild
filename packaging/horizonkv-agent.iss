#ifndef AppVersion
  #define AppVersion "0.9.0"
#endif

#define AppName "HorizonKV Local Agent"
#define AppExeName "HorizonKVAgent.exe"

[Setup]
AppId={{7D49D0C3-7883-4E0A-B68F-54364198087D}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Thenewoneson
DefaultDirName={localappdata}\Programs\HorizonKV Local Agent
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExeName}
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=HorizonKV-Local-Agent-Setup
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
PrivilegesRequired=lowest
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=yes
DiskSpanning=yes
CloseApplications=yes
RestartApplications=no
Uninstallable=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "..\dist\HorizonKVAgent\*"; DestDir: "{app}"; Excludes: "models\Qwen2.5-1.5B-Instruct\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\HorizonKVAgent\models\Qwen2.5-1.5B-Instruct\*"; DestDir: "{app}\models\Qwen2.5-1.5B-Instruct"; Flags: ignoreversion recursesubdirs createallsubdirs nocompression

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "Launch {#AppName}"; Flags: postinstall nowait skipifsilent

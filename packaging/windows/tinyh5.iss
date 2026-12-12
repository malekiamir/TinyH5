; TinyH5 Inno Setup script (Milestone 6 contract 6.3 and 5.4). Requires Inno Setup 6.3 or later.
;
; scripts/ship/windows.py compiles it (iscc_command):
;   ISCC.exe /DAppVersion=<version> /DSourceDir=<one-folder bundle> /DRepoDir=<repository>
;            /DOutputDir=<output folder> /DOutputBase=<installer file name without .exe>
;            /DIconFile=<repository>\packaging\icons\TinyH5.ico
;            [/DSign=1 /Stinyh5sign=<signtool command>] <repository>\packaging\windows\tinyh5.iss
;
; The version lives only in pyproject.toml (rule 79), so this file holds no version number:
; AppVersion comes from the command line, and the four-number VersionInfoVersion is read from
; the version resource of the bundled TinyH5.exe, which ship.windows.version_file writes from
; the same version (a suffix such as "rc1" is dropped there and kept in the text versions).
;
; Installs per user by default (no administrator prompt, {autopf} = %LOCALAPPDATA%\Programs);
; the privileges dialog or /ALLUSERS installs for all users ({autopf} = Program Files). HKA is
; HKEY_CURRENT_USER in a per-user install and HKEY_LOCAL_MACHINE in an all-users install.

#ifndef AppVersion
  #error AppVersion is not defined: pass /DAppVersion=<the version in pyproject.toml>
#endif
#ifndef SourceDir
  #error SourceDir is not defined: pass /DSourceDir=<the PyInstaller one-folder bundle>
#endif
#ifndef RepoDir
  #error RepoDir is not defined: pass /DRepoDir=<the repository root>
#endif
#ifndef OutputDir
  #error OutputDir is not defined: pass /DOutputDir=<the folder for the installer>
#endif
#ifndef OutputBase
  #error OutputBase is not defined: pass /DOutputBase=<the installer file name without .exe>
#endif
#ifndef IconFile
  #error IconFile is not defined: pass /DIconFile=<the repository's packaging\icons\TinyH5.ico>
#endif

#define AppExeFile AddBackslash(SourceDir) + "TinyH5.exe"
#if !FileExists(AppExeFile)
  #error SourceDir holds no TinyH5.exe: build the bundle first
#endif
#define VersionNumbers GetVersionNumbersString(AppExeFile)
#if VersionNumbers == ""
  #error TinyH5.exe has no version resource: build it with ship.windows.version_file
#endif

[Setup]
AppId={{2D515C5A-AA0F-4587-A4B0-15C9FC9A3BDD}
AppName=TinyH5
AppVersion={#AppVersion}
AppVerName=TinyH5 {#AppVersion}
AppPublisher=TinyH5 project
AppCopyright=MIT License
VersionInfoVersion={#VersionNumbers}
VersionInfoTextVersion={#AppVersion}
VersionInfoProductVersion={#VersionNumbers}
VersionInfoProductTextVersion={#AppVersion}
VersionInfoDescription=TinyH5 Setup
UninstallDisplayName=TinyH5
UninstallDisplayIcon={app}\TinyH5.exe
DefaultDirName={autopf}\TinyH5
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
ChangesAssociations=yes
CloseApplications=yes
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
SetupIconFile={#IconFile}
LicenseFile={#RepoDir}\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBase}
#ifdef Sign
SignTool=tinyh5sign
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "associate"; Description: "Open .h5, .hdf5 and .he5 files with TinyH5"; GroupDescription: "File types:"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\TinyH5"; Filename: "{app}\TinyH5.exe"
Name: "{autodesktop}\TinyH5"; Filename: "{app}\TinyH5.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TinyH5.exe"; Description: "{cm:LaunchProgram,TinyH5}"; Flags: nowait postinstall skipifsilent

[Registry]
; ProgIDs (always): "HDF5 file" for the HDF5 extensions, the data-file ProgID for the others.
Root: HKA; Subkey: "Software\Classes\TinyH5.HDF5File"; ValueType: string; ValueName: ""; ValueData: "HDF5 file"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\TinyH5.HDF5File\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\TinyH5.exe,0"
Root: HKA; Subkey: "Software\Classes\TinyH5.HDF5File\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\TinyH5.exe"" ""%1"""
Root: HKA; Subkey: "Software\Classes\TinyH5.DataFile"; ValueType: string; ValueName: ""; ValueData: "Scientific data file (TinyH5)"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\TinyH5.DataFile\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\TinyH5.exe,0"
Root: HKA; Subkey: "Software\Classes\TinyH5.DataFile\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\TinyH5.exe"" ""%1"""
; Open With (always): three lines per extension, in the order of the file-type table. The
; uninstaller runs them in reverse: the OpenWithProgids value goes, then each key only if empty.
Root: HKA; Subkey: "Software\Classes\.h5"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.h5\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.h5\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.HDF5File"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.hdf5"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.hdf5\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.hdf5\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.HDF5File"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.he5"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.he5\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.he5\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.HDF5File"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.hdf"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.hdf\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.hdf\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.DataFile"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.nc"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.nc\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.nc\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.DataFile"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.nc4"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.nc4\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.nc4\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.DataFile"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.mat"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.mat\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.mat\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.DataFile"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.h5ad"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.h5ad\OpenWithProgids"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\.h5ad\OpenWithProgids"; ValueType: string; ValueName: "TinyH5.DataFile"; ValueData: ""; Flags: uninsdeletevalue
; Applications key (always): the "Open With" name, the supported extensions and the command.
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "TinyH5"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".h5"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".hdf5"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".he5"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".hdf"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".nc"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".nc4"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".mat"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\SupportedTypes"; ValueType: string; ValueName: ".h5ad"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\Applications\TinyH5.exe\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\TinyH5.exe"" ""%1"""
; Default (task "associate" only, rule 86): the three HDF5 extensions. The uninstaller's [Code]
; removes each default value while it still names TinyH5.HDF5File.
Root: HKA; Subkey: "Software\Classes\.h5"; ValueType: string; ValueName: ""; ValueData: "TinyH5.HDF5File"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\.hdf5"; ValueType: string; ValueName: ""; ValueData: "TinyH5.HDF5File"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\.he5"; ValueType: string; ValueName: ""; ValueData: "TinyH5.HDF5File"; Tasks: associate

[Code]
const
  HDF5ProgId = 'TinyH5.HDF5File';

{ Deletes the default value of Software\Classes\<Extension> only while it still equals TinyH5's
  ProgID, so a choice another program made after the install survives the uninstall. }
procedure RemoveDefaultIfOurs(const Extension: String);
var
  Key: String;
  Value: String;
begin
  Key := 'Software\Classes\' + Extension;
  if RegQueryStringValue(HKA, Key, '', Value) then
    if CompareText(Value, HDF5ProgId) = 0 then
      RegDeleteValue(HKA, Key, '');
end;

{ usUninstall runs before the uninstaller removes the [Registry] entries: with the default value
  gone, the uninsdeletekeyifempty lines then delete each extension key the install created. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    RemoveDefaultIfOurs('.h5');
    RemoveDefaultIfOurs('.hdf5');
    RemoveDefaultIfOurs('.he5');
  end;
end;

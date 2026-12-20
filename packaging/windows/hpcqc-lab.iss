; hpcqc lab - Windows installer (Inno Setup 6). Build with packaging/windows/build_installer.sh, which stages
; the files below into packaging\windows\stage and calls ISCC with /DAppVersion=<pyproject version>.
;
; What it installs (per user, no administrator rights):
;   {app}\uv.exe                 uv (Astral), creates the private Python and installs the packages
;   {app}\wheels\hpcqc-*.whl     the experiment suite
;   {app}\requirements.txt       pinned dependencies (exported from uv.lock)
;   {app}\data\                  default configs, estimator data, bibliography -> copied to %USERPROFILE%\hpcqc-lab
;   {app}\hpcqc-lab.cmd          launcher (GUI) and hpcqc-terminal.cmd (command line)
; At the end of the installation setup_env.cmd creates {app}\venv with Python 3.11 (downloaded by uv, kept in
; {app}\python) and installs the packages: an internet connection is needed, about 1 GB of downloads.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "hpcqc lab"
#define AppExe "hpcqc-lab.cmd"

[Setup]
AppId={{6C1C5B43-7E0B-4A55-9C1B-5F1A3F2E9D10}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=hpcqc (TUM CAPS thesis project)
AppComments=Static and adaptive variational algorithms (QAOA, VQE, ADAPT families) with live views and exact Lie-algebra logging
DefaultDirName={localappdata}\Programs\hpcqc-lab
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=hpcqc-lab-setup-{#AppVersion}
SetupIconFile=stage\hpcqc.ico
UninstallDisplayIcon={app}\hpcqc.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
InfoBeforeFile=stage\INSTALL_NOTES.txt

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "stage\uv.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "stage\wheels\*.whl"; DestDir: "{app}\wheels"; Flags: ignoreversion
Source: "stage\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "stage\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "setup_env.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "hpcqc-lab.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "hpcqc-terminal.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "stage\hpcqc.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "stage\INSTALL_NOTES.txt"; DestDir: "{app}"; DestName: "README.txt"; Flags: ignoreversion

[InstallDelete]
; an upgrade: only the new wheel may be there
Type: files; Name: "{app}\wheels\hpcqc-*.whl"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; IconFilename: "{app}\hpcqc.ico"; Comment: "Start the experiment suite in your browser"
Name: "{group}\hpcqc terminal"; Filename: "{app}\hpcqc-terminal.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\hpcqc.ico"; Comment: "Command line: hpcqc try / run / results"
Name: "{group}\Experiments folder"; Filename: "{%USERPROFILE}\hpcqc-lab"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; IconFilename: "{app}\hpcqc.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName} now"; Flags: postinstall nowait skipifsilent shellexec

[UninstallDelete]
; the environment created at install time (your experiments in %USERPROFILE%\hpcqc-lab are kept)
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\uv-cache"
Type: files; Name: "{app}\install.log"

[Code]
var
  GpuPage: TInputOptionWizardPage;

function HasNvidiaGpu(): Boolean;
var
  Code: Integer;
begin
  Result := Exec(ExpandConstant('{cmd}'), '/c nvidia-smi -L >nul 2>&1', '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
end;

procedure InitializeWizard();
begin
  GpuPage := CreateInputOptionPage(wpSelectTasks,
    'GPU engine', 'Simulate large problems on an NVIDIA GPU?',
    'The suite runs on the CPU everywhere. With an NVIDIA GPU and a current driver it can also use CuPy (CUDA 12) ' +
    'for state vectors from 15 qubits up, which is 2-20x faster there. This adds about 600 MB of downloads.',
    False, False);
  GpuPage.Add('Install the GPU engine (CuPy for CUDA 12)');
  GpuPage.Values[0] := HasNvidiaGpu();
end;

function GpuArg(): String;
begin
  if GpuPage.Values[0] then Result := 'gpu' else Result := 'nogpu';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
  Page: TOutputMarqueeProgressWizardPage;
  Params: String;
begin
  if CurStep <> ssPostInstall then exit;
  Params := '/c ""' + ExpandConstant('{app}\setup_env.cmd') + '" "' + ExpandConstant('{app}') + '" ' + GpuArg() + '"';
  Page := CreateOutputMarqueeProgressPage('Setting up Python',
    'Creating a private Python 3.11 environment and downloading the packages (a few minutes; internet needed).');
  Page.Show();
  try
    Page.Animate();
    if not Exec(ExpandConstant('{cmd}'), Params, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
      MsgBox('Setting up the Python environment failed (code ' + IntToStr(Code) + ').' + #13#10 +
             'Details: ' + ExpandConstant('{app}\install.log') + #13#10#13#10 +
             'Check the internet connection, then run setup_env.cmd from the install folder again, ' +
             'or reinstall.', mbError, MB_OK);
  finally
    Page.Hide();
  end;
end;

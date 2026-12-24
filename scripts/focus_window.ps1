# Brings a window to the front without clicking in it.  -ProcessId <pid>  or  -Name <process name>
param([int]$ProcessId = 0, [string]$Name = "")
Add-Type @'
using System; using System.Runtime.InteropServices;
public class KkFocus {
 [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
 [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
 [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
 [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
 [DllImport("user32.dll")] public static extern void keybd_event(byte k, byte s, uint f, UIntPtr e);
}
'@
if ($ProcessId -ne 0) { $p = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue }
else { $p = Get-Process $Name -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1 }
if (-not $p -or $p.MainWindowHandle -eq 0) { "no window"; exit 1 }
$h = $p.MainWindowHandle
if ([KkFocus]::IsIconic($h)) { [KkFocus]::ShowWindow($h, 9) | Out-Null }
[KkFocus]::keybd_event(0x12,0,0,[UIntPtr]::Zero); [KkFocus]::keybd_event(0x12,0,2,[UIntPtr]::Zero)
[KkFocus]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 500
"focused=$([KkFocus]::GetForegroundWindow() -eq $h) title='$($p.MainWindowTitle)'"

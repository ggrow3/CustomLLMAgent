' Run one of this folder's PowerShell scripts with no window at all.
'
'   wscript scripts\hidden.vbs start.ps1 -Hidden
'
' A .cmd file or a shortcut to powershell.exe always shows a console window,
' if only for a moment. Windows Script Host can start a program with its
' window hidden, so the shortcuts and the .cmd files go through this file.
Option Explicit
Dim shell, folder, command, i
Set shell = CreateObject("WScript.Shell")
folder = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
If WScript.Arguments.Count = 0 Then
    WScript.Echo "usage: wscript hidden.vbs <script.ps1> [arguments]"
    WScript.Quit 2
End If
command = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & _
    folder & "\" & WScript.Arguments(0) & """"
For i = 1 To WScript.Arguments.Count - 1
    command = command & " """ & WScript.Arguments(i) & """"
Next
shell.Run command, 0, False

"""Run Python inside a Windows AppContainer that has no network capability.

MediaPipe sends usage metrics to Google and has no off switch. Windows blocks all
network access of an AppContainer process that was granted no capability. This
needs no administrator rights and changes no firewall, DNS or hosts settings.

provision() creates one per-user AppContainer profile and copies Python, the
installed packages, this project's code and the model into its private folder.
Nothing outside that folder has its permissions changed. remove() deletes both.
"""

from __future__ import annotations

import ctypes
import msvcrt
import os
import shutil
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path

PROFILE = "gestro.inference"
REPOSITORY = Path(__file__).resolve().parents[3]


class IsolationError(Exception):
    pass


class _SecurityCapabilities(ctypes.Structure):
    _fields_ = [("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.c_void_p),
                ("CapabilityCount", wintypes.DWORD), ("Reserved", wintypes.DWORD)]


class _StartupInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR),
                ("lpDesktop", wintypes.LPWSTR), ("lpTitle", wintypes.LPWSTR)] + [
        (n, wintypes.DWORD) for n in ("dwX", "dwY", "dwXSize", "dwYSize", "dwXCountChars",
                                      "dwYCountChars", "dwFillAttribute", "dwFlags")] + [
        ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


def _libraries():
    if sys.platform != "win32":
        raise IsolationError("AppContainer isolation exists only on Windows.")
    return (ctypes.WinDLL("userenv"), ctypes.WinDLL("kernel32", use_last_error=True),
            ctypes.WinDLL("advapi32"))


def _sid() -> ctypes.c_void_p:
    userenv, _, _ = _libraries()
    sid = ctypes.c_void_p()
    userenv.CreateAppContainerProfile.restype = ctypes.c_long
    result = userenv.CreateAppContainerProfile(PROFILE, PROFILE, "Gestro offline inference",
                                               None, 0, ctypes.byref(sid))
    if result & 0xFFFFFFFF == 0x800700B7:  # already exists
        result = userenv.DeriveAppContainerSidFromAppContainerName(PROFILE, ctypes.byref(sid))
    if result:
        raise IsolationError(f"Could not create the AppContainer: HRESULT {result & 0xFFFFFFFF:#x}")
    return sid


def is_isolated() -> bool:
    """True only inside an AppContainer that holds no capability at all."""
    if sys.platform != "win32":
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                           wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        return False
    try:
        def read(kind):  # first number of a token information class, or None
            data, size = ctypes.create_string_buffer(4096), wintypes.DWORD()
            if not advapi.GetTokenInformation(token, kind, data, 4096, ctypes.byref(size)):
                return None
            return ctypes.cast(data, ctypes.POINTER(wintypes.DWORD))[0]

        # 29 = TokenIsAppContainer, 30 = TokenCapabilities (first field: count)
        return read(29) == 1 and read(30) == 0
    finally:
        kernel.CloseHandle(token)


def folder() -> Path:
    """The container's private folder (it may read and write here only)."""
    userenv, _, advapi = _libraries()
    text, path = wintypes.LPWSTR(), wintypes.LPWSTR()
    advapi.ConvertSidToStringSidW(_sid(), ctypes.byref(text))
    userenv.GetAppContainerFolderPath.restype = ctypes.c_long
    if userenv.GetAppContainerFolderPath(text.value, ctypes.byref(path)):
        raise IsolationError("Could not find the AppContainer folder.")
    return Path(path.value)


def provision() -> Path:
    """Copy what the isolated process needs. Safe to call again."""
    home = folder() / "runtime"
    ignore = shutil.ignore_patterns("__pycache__", "site-packages", "test", "tests", "tkinter")
    base = Path(sys.base_prefix)
    if not (home / "complete").exists():
        shutil.copytree(base, home / "python", ignore=ignore, dirs_exist_ok=True,
                        ignore_dangling_symlinks=True)
        shutil.copytree(REPOSITORY / ".venv/Lib/site-packages", home / "packages",
                        ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        (home / "complete").write_text("ok")
    # Project code, settings and model are refreshed every time.
    for name in ("src/gesturecontrol", "configs", "assets/mediapipe"):
        target = home / "project" / name
        shutil.rmtree(target, ignore_errors=True)
        skip = shutil.ignore_patterns("__pycache__", "same_person_links.json")
        shutil.copytree(REPOSITORY / name, target, ignore=skip)
    (home / "temp").mkdir(exist_ok=True)
    return home


def remove() -> None:
    userenv, _, _ = _libraries()
    userenv.DeleteAppContainerProfile(PROFILE)


def launch(arguments: list[str], stdin: int, stdout: int, stderr: int):
    """Start the copied Python in the container. The three arguments are file
    descriptors. Returns (process handle, process id)."""
    home = provision()
    _, kernel, _ = _libraries()
    capabilities = _SecurityCapabilities(_sid(), None, 0, 0)  # no capability: no network

    handles = [msvcrt.get_osfhandle(d) for d in (stdin, stdout, stderr)]
    inherited = list(dict.fromkeys(handles))  # the child gets these handles and no others
    handle_list = (wintypes.HANDLE * len(inherited))(*inherited)

    size = ctypes.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attributes = ctypes.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(attributes, 2, 0, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p]
    if not kernel.UpdateProcThreadAttribute(  # 0x20009 = security capabilities
            attributes, 0, 0x20009, ctypes.byref(capabilities), ctypes.sizeof(capabilities),
            None, None):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.UpdateProcThreadAttribute(  # 0x20002 = handle list
            attributes, 0, 0x20002, ctypes.byref(handle_list), ctypes.sizeof(handle_list),
            None, None):
        raise ctypes.WinError(ctypes.get_last_error())

    startup = _StartupInfoEx()
    startup.StartupInfo.cb = ctypes.sizeof(startup)
    startup.StartupInfo.dwFlags = 0x100  # use the given standard handles
    for handle in inherited:
        os.set_handle_inheritable(handle, True)
    (startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput,
     startup.StartupInfo.hStdError) = handles
    startup.lpAttributeList = ctypes.addressof(attributes)

    environment = {k: os.environ[k] for k in ("SystemRoot", "SystemDrive", "windir",
                                              "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
                   if k in os.environ}
    temp = str(home / "temp")
    environment.update(
        PATH=f"{home / 'python'};{os.environ['SystemRoot']}\\System32",
        PYTHONHOME=str(home / "python"),
        PYTHONPATH=f"{home / 'project/src'};{home / 'packages'}",
        PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", TEMP=temp, TMP=temp,
        LOCALAPPDATA=temp, APPDATA=temp, USERPROFILE=temp, MPLCONFIGDIR=temp)
    block = ctypes.create_unicode_buffer(
        "".join(f"{k}={v}\0" for k, v in sorted(environment.items(), key=lambda i: i[0].upper()))
        + "\0")
    command = ctypes.create_unicode_buffer(
        subprocess.list2cmdline([str(home / "python/python.exe"), *arguments]))
    information = _ProcessInformation()
    flags = 0x00080000 | 0x00000400 | 0x08000000  # extended info, unicode env, no window
    created = kernel.CreateProcessW(None, command, None, None, True, flags, block, str(home),
                                    ctypes.byref(startup), ctypes.byref(information))
    error = ctypes.get_last_error()
    for handle in inherited:
        os.set_handle_inheritable(handle, False)
    if not created:
        raise ctypes.WinError(error)
    kernel.CloseHandle(information.hThread)
    return information.hProcess, information.dwProcessId


def wait(process, timeout_s: float = 600) -> int:
    """Wait for the process, end it if it takes too long, return its exit code."""
    _, kernel, _ = _libraries()
    code = wintypes.DWORD()
    if kernel.WaitForSingleObject(wintypes.HANDLE(process), int(timeout_s * 1000)):
        kernel.TerminateProcess(wintypes.HANDLE(process), 1)
        kernel.WaitForSingleObject(wintypes.HANDLE(process), 5000)
    kernel.GetExitCodeProcess(wintypes.HANDLE(process), ctypes.byref(code))
    kernel.CloseHandle(wintypes.HANDLE(process))
    return code.value


def terminate(pid: int) -> None:
    """End a hung worker; its pipes then close."""
    _, kernel, _ = _libraries()
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
    if handle:
        kernel.TerminateProcess(wintypes.HANDLE(handle), 1)
        kernel.CloseHandle(wintypes.HANDLE(handle))

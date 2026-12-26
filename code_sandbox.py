"""Run a Python program that nobody has read (a model's answer, a dataset's solution or test).

``run_python(source, ...)`` starts the program with this interpreter, in an empty temporary
folder, and returns what it printed and how it ended. The program

  * cannot use the network or start other programs,
  * cannot read the home folder, tokens, the caller's environment or other processes,
  * cannot write anywhere but in its own temporary folder, which is deleted afterwards,
  * is stopped at the time limit, at 3 GiB of memory, at 64 MiB per written file and at 256 MiB,
    2000 files (looked at every 0.1 s) or 256 threads (Linux) in all.

Linux: seccomp and Landlock (kernel 5.13 or newer, and a container that allows it); root also
changes to a user id of its own. That alone is not enough: files that every user may read, such as
a clone's .git/config or the command lines in /proc, can hold tokens. macOS: ``sandbox-exec``.
``require_sandbox()`` checks all of this with a small program before anything else runs, and
raises ``SandboxUnavailable`` when the machine cannot do it: untrusted code is then not run.

Only the standard library, and nothing from this repository, so that the file can be copied alone.
"""
from __future__ import annotations

import json
import os
import sys

MEMORY_BYTES = 3 * 1024**3  # heap (Linux) or resident memory (macOS)
ADDRESS_SPACE_BYTES = 8 * 1024**3  # OpenBLAS reserves several GiB that it never uses
FILE_BYTES = 64 * 1024**2
FOLDER_BYTES = 256 * 1024**2
FOLDER_FILES = 2000
THREADS = 256


class SandboxUnavailable(RuntimeError):
    """This machine cannot confine the program, so it was not run."""


# ---------------------------------------------------------------------------
# Child side: confine this process, then become the program
# ---------------------------------------------------------------------------
# name: (x86_64, aarch64); None where the architecture has no such call
_DENIED = {
    "socket": (41, 198), "fork": (57, None), "vfork": (58, None),
    "tkill": (200, 130), "rt_sigqueueinfo": (129, 138), "rt_tgsigqueueinfo": (297, 240),
    "pidfd_open": (434, 434), "pidfd_send_signal": (424, 424), "pidfd_getfd": (438, 438),
    "ptrace": (101, 117), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271),
    "process_madvise": (440, 440), "setpriority": (141, 140), "ioprio_set": (251, 30),
    "mount": (165, 40), "umount2": (166, 39), "pivot_root": (155, 41), "chroot": (161, 51),
    "unshare": (272, 97), "setns": (308, 268), "open_tree": (428, 428), "move_mount": (429, 429),
    "fsopen": (430, 430), "fsconfig": (431, 431), "fsmount": (432, 432), "fspick": (433, 433),
    "mount_setattr": (442, 442), "open_by_handle_at": (304, 265),
    "bpf": (321, 280), "perf_event_open": (298, 241), "io_uring_setup": (425, 425),
    "userfaultfd": (323, 282), "keyctl": (250, 219), "add_key": (248, 217), "request_key": (249, 218),
    "init_module": (175, 105), "finit_module": (313, 273), "delete_module": (176, 106),
    "kexec_load": (246, 104), "kexec_file_load": (320, 294), "reboot": (169, 142),
    "swapon": (167, 224), "swapoff": (168, 225), "sethostname": (170, 161),
    "setdomainname": (171, 162), "settimeofday": (164, 170), "clock_settime": (227, 112),
    "adjtimex": (159, 171), "acct": (163, 89), "quotactl": (179, 60),
    # memory and disk that no limit counts
    "memfd_create": (319, 279), "memfd_secret": (447, 447), "fallocate": (285, 47),
    "shmget": (29, 194), "shmctl": (31, 195), "shmat": (30, 196), "msgget": (68, 186),
    "semget": (64, 190), "mq_open": (240, 180),
    # Landlock does not cover these on every kernel
    "truncate": (76, 45), "chmod": (90, None), "fchmodat": (268, 53), "fchmodat2": (452, 452),
    "chown": (92, None), "lchown": (94, None), "fchownat": (260, 54),
    "setxattr": (188, 5), "lsetxattr": (189, 6), "removexattr": (197, 14), "lremovexattr": (198, 15),
    "setxattrat": (463, 463), "removexattrat": (466, 466), "file_setattr": (469, 469),
}
_CLONE = (56, 220)
_CLONE3 = (435, 435)
# kill, tgkill, prlimit64, sched_setaffinity, sched_setscheduler, sched_setparam, sched_setattr
_OWN_PID_ONLY = ((62, 129), (234, 131), (302, 261), (203, 122), (144, 119), (142, 118), (314, 274))
_FCNTL = (72, 25)
_FCNTL_DENIED = (8, 15)  # F_SETOWN, F_SETOWN_EX: a pipe then sends signals to any process of this user
_MACHINES = {"x86_64": (0, 0xC000003E), "aarch64": (1, 0xC00000B7)}


def _syscall(libc, *args):
    import ctypes

    res = libc.syscall(*args)
    if res < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return res


def _prctl(libc, *args):
    import ctypes

    padded = [ctypes.c_ulong(a) if isinstance(a, int) else a for a in args]
    padded += [ctypes.c_ulong(0)] * (5 - len(padded))
    if libc.prctl(*padded) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def _install_seccomp(libc):
    import ctypes

    machine = os.uname().machine
    if machine not in _MACHINES:
        raise OSError(f"no system call list for {machine}")
    col, audit_arch = _MACHINES[machine]
    allow, kill = 0x7FFF0000, 0x80000000
    eperm, enosys = 0x00050000 | 1, 0x00050000 | 38
    load, jeq, jset, jge, ret = 0x20, 0x15, 0x45, 0x35, 0x06
    prog = [
        (load, 0, 0, 4), (jeq, 1, 0, audit_arch), (ret, 0, 0, kill),
        (load, 0, 0, 0),
    ]
    if machine == "x86_64":  # the x32 calls have numbers of their own
        prog += [(jge, 0, 1, 0x40000000), (ret, 0, 0, kill)]
    for numbers in _DENIED.values():
        if numbers[col] is not None:
            prog += [(jeq, 0, 1, numbers[col]), (ret, 0, 0, eperm)]
    prog += [(jeq, 0, 1, _CLONE3[col]), (ret, 0, 0, enosys)]  # the C library then uses clone
    # clone: threads only. Argument 0 is at offset 16.
    prog += [(jeq, 0, 4, _CLONE[col]), (load, 0, 0, 16), (jset, 0, 1, 0x00010000),
             (ret, 0, 0, allow), (ret, 0, 0, eperm)]
    for numbers in _OWN_PID_ONLY:
        prog += [(jeq, 0, 5, numbers[col]), (load, 0, 0, 16), (jeq, 1, 0, 0),
                 (jeq, 0, 1, os.getpid()), (ret, 0, 0, allow), (ret, 0, 0, eperm)]
    prog += [(jeq, 0, 5, _FCNTL[col]), (load, 0, 0, 24), (jeq, 1, 0, _FCNTL_DENIED[0]),
             (jeq, 0, 1, _FCNTL_DENIED[1]), (ret, 0, 0, eperm), (ret, 0, 0, allow)]
    prog.append((ret, 0, 0, allow))

    class Insn(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Insn))]

    insns = (Insn * len(prog))(*[Insn(*p) for p in prog])
    _prctl(libc, 22, 2, ctypes.byref(Prog(len(prog), insns)))  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER


def _install_landlock(libc, read_paths, write_paths):
    """Allow only these paths. OSError when the kernel or the container has no Landlock."""
    import ctypes
    import stat

    abi = _syscall(libc, 444, None, ctypes.c_size_t(0), ctypes.c_uint(1))
    n_rights = 13 + (abi >= 2) + (abi >= 3) + (abi >= 5)  # refer, truncate, ioctl on devices
    all_rights = (1 << n_rights) - 1
    file_rights = all_rights & (0b111 | 1 << 14 | 1 << 15)
    fields = [all_rights] + ([0b11] if abi >= 4 else []) + ([0b11] if abi >= 6 else [])
    attr = (ctypes.c_uint64 * len(fields))(*fields)
    ruleset = _syscall(libc, 444, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint(0))

    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    for paths, rights in ((read_paths, 0b1101), (write_paths, all_rights)):
        for path in paths:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                rights_here = rights & file_rights
            else:
                rights_here = rights
            rule = PathRule(rights_here, fd)
            _syscall(libc, 445, ctypes.c_int(ruleset), ctypes.c_int(1), ctypes.byref(rule), ctypes.c_uint(0))
            os.close(fd)
    _syscall(libc, 446, ctypes.c_int(ruleset), ctypes.c_uint(0))
    os.close(ruleset)


def _drop_capabilities(libc):
    """Root without the rights of root: a file of another user or a token of root's stays shut."""
    import ctypes

    _prctl(libc, 28, 0xEF)  # PR_SET_SECUREBITS: exec gives root nothing back, locked
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)
    data = (ctypes.c_uint32 * 6)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)) != 0:
        raise OSError(ctypes.get_errno(), "capset")


def _launch(spec):
    import resource

    status_fd = spec["status_fd"]
    os.set_inheritable(status_fd, False)
    try:
        limits = [("RLIMIT_CORE", 0), ("RLIMIT_FSIZE", FILE_BYTES), ("RLIMIT_NOFILE", 64),
                  ("RLIMIT_CPU", spec["cpu_s"])]
        if sys.platform.startswith("linux"):
            limits += [("RLIMIT_DATA", MEMORY_BYTES), ("RLIMIT_AS", ADDRESS_SPACE_BYTES)]
        for name, value in limits:
            resource.setrlimit(getattr(resource, name), (value, value))
        if spec["mode"] in ("uid", "landlock"):
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            _prctl(libc, 38, 1)  # PR_SET_NO_NEW_PRIVS: no sudo, and lets a normal user install the rest
            _install_landlock(libc, spec["read"], spec["write"])
            if spec["mode"] == "uid":
                os.setgroups([])
                os.setresgid(spec["uid"], spec["uid"], spec["uid"])
                os.setresuid(spec["uid"], spec["uid"], spec["uid"])
            elif os.geteuid() == 0:
                _drop_capabilities(libc)
            _install_seccomp(libc)
        if not os.access(spec["argv"][0], os.X_OK):
            raise OSError(f"{spec['argv'][0]} is out of reach in the sandbox")
        os.write(status_fd, b"ready")
        os.execv(spec["argv"][0], spec["argv"])
    except BaseException as exc:
        os.write(status_fd, f" failed: {type(exc).__name__}: {exc}".encode()[:400])
        os._exit(70)


if __name__ == "__main__":
    _launch(json.loads(sys.argv[1]))


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------
import contextlib  # noqa: E402  (the child does not pay for these)
import random  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, NamedTuple, Optional  # noqa: E402


class SandboxResult(NamedTuple):
    returncode: Optional[int]  # None when the program was stopped at a limit
    stdout: str
    stderr: str
    stopped: str  # "", "timeout", "memory", "threads" or "disk"; from run_tests also "ended before the tests"
    seconds: float  # without the time the sandbox needs to start

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def reason(self) -> str:
        """One short line on how it ended."""
        if self.ok:
            return "ok"
        if self.stopped:
            return self.stopped
        lines = (self.stderr or self.stdout).strip().splitlines()
        return lines[-1][:160] if lines else f"rc={self.returncode}"


def _python_paths() -> list:
    found = [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix]
    found += [str(Path(sys.executable).parent), str(Path(sys.executable).resolve().parent)]
    found += [os.path.realpath(p) for p in found]
    return [p for p in dict.fromkeys(found) if p not in ("/", str(Path.home()))]


def _clean_env(workdir: str) -> Dict[str, str]:
    env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "TMPDIR": workdir, "LANG": "C.UTF-8"}
    for name in ("OPENBLAS", "OMP", "MKL", "NUMEXPR"):
        env[f"{name}_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env


def _seatbelt_profile(workdir: str) -> str:
    """macOS. The last rule that matches decides."""

    def subpaths(paths) -> str:
        real = dict.fromkeys(os.path.realpath(p) for p in paths)
        return " ".join(f"(subpath {json.dumps(p, ensure_ascii=False)})" for p in real)

    private = [str(Path.home()), "/Users", "/Volumes", "/private/tmp", "/private/var/folders",
               "/Library/Keychains", "/private/var/root"]
    private += [os.environ[k] for k in ("HF_HOME", "HF_TOKEN_PATH") if os.environ.get(k)]
    python = subpaths(_python_paths())
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny mach-lookup)",
        '(allow mach-lookup (global-name "com.apple.system.opendirectoryd.libinfo"))',
        "(deny appleevent-send)",
        "(deny signal)",
        "(allow signal (target self))",
        "(deny process-info*)",
        "(allow process-info* (target self))",
        '(deny sysctl-read (sysctl-name-prefix "kern.procargs"))',
        "(deny process-fork)",  # a child in a session of its own would outlive the time limit
        f"(deny process-exec*)\n(allow process-exec* {python})",
        f"(deny file-read* {subpaths(private)})",
        "(allow file-read-metadata)",
        f"(allow file-read* {python} {subpaths([workdir])})",
        "(deny file-write*)",
        f'(allow file-write* {subpaths([workdir])} (literal "/dev/null"))',
    ])


def _group_memory(pgid: int) -> int:
    """Resident bytes of a process group: macOS has no working memory limit for a process."""
    out = subprocess.run(["ps", "-axo", "pgid=,rss="], capture_output=True, text=True).stdout
    rows = (line.split() for line in out.splitlines())
    return 1024 * sum(int(r[1]) for r in rows if len(r) == 2 and r[0] == str(pgid))


def _process_limit(pid: int, mode: str) -> str:
    """"memory" or "threads" when the program has too much of it. On Linux RLIMIT_DATA leaves out shared memory."""
    if mode == "seatbelt":
        return "memory" if _group_memory(pid) > MEMORY_BYTES else ""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return ""
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    if 1024 * int(fields.get("VmRSS", "0").split()[0]) > MEMORY_BYTES:  # no VmRSS once it has ended
        return "memory"
    return "threads" if int(fields.get("Threads", "1")) > THREADS else ""


def _folder_limit(folder: str) -> str:
    """"disk" when the program has written too much, or made a folder that cannot be looked into."""
    size = count = 0
    waiting = [folder]
    while waiting:
        try:
            with os.scandir(waiting.pop()) as entries:
                for entry in entries:
                    count += 1
                    try:
                        size += entry.stat(follow_symlinks=False).st_blocks * 512
                    except FileNotFoundError:
                        continue
                    if size > FOLDER_BYTES or count > FOLDER_FILES:
                        return "disk"
                    if entry.is_dir(follow_symlinks=False):
                        waiting.append(entry.path)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            return "disk"
    return ""


@contextlib.contextmanager
def _temporary_folder():
    """Deleted whatever the program left in it: Python's own way gives up on very deep folders."""
    outer = tempfile.mkdtemp(prefix="sandbox_")
    try:
        yield outer
    finally:
        try:
            shutil.rmtree(outer)
        except (OSError, RecursionError):
            for command in (["chmod", "-R", "u+rwX"], ["rm", "-rf"]):
                subprocess.run([*command, outer], stderr=subprocess.DEVNULL)


def _run(mode: str, source: str, stdin: str, timeout_s: float, files: Dict[str, str]) -> SandboxResult:
    with _temporary_folder() as outer:
        work = os.path.join(os.path.realpath(outer), "work")
        os.mkdir(work)
        for name, text in {**files, "main.py": source}.items():
            Path(work, name).write_text(text, encoding="utf-8", errors="surrogatepass")
        argv = [sys.executable, "-I", os.path.join(work, "main.py")]
        io_paths = [os.path.join(outer, n) for n in ("in", "out", "err")]
        Path(io_paths[0]).write_text(stdin, encoding="utf-8", errors="surrogatepass")
        uid = random.SystemRandom().randrange(20000, 60000)
        if mode == "uid":
            os.chmod(outer, 0o711)
            for path in [work, io_paths[0], *(os.path.join(work, n) for n in os.listdir(work))]:
                os.chown(path, uid, uid)
        elif mode == "seatbelt":
            argv = ["/usr/bin/sandbox-exec", "-p", _seatbelt_profile(work), *argv]
        # Its own input: some programs open /dev/stdin, which leads to this file.
        read = [io_paths[0], "/usr", "/lib", "/lib32", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/localtime",
                f"/etc/python{sys.version_info.major}.{sys.version_info.minor}",
                "/dev/zero", "/dev/random", "/dev/urandom", "/sys/devices/system/cpu", *_python_paths()]
        status_r, status_w = os.pipe()
        spec = {"mode": mode, "argv": argv, "uid": uid, "read": read, "write": [work, "/dev/null"],
                "status_fd": status_w, "cpu_s": 2 * int(timeout_s) + 5}
        try:
            with open(io_paths[0], "rb") as fin, open(io_paths[1], "wb") as fout, open(io_paths[2], "wb") as ferr:
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-S", os.path.abspath(__file__), json.dumps(spec)],
                    stdin=fin, stdout=fout, stderr=ferr, cwd=work, env=_clean_env(work),
                    pass_fds=(status_w,), start_new_session=True,
                )
        finally:
            os.close(status_w)
        stopped = ""
        try:
            with os.fdopen(status_r, "rb") as status_pipe:
                status = status_pipe.read()  # ends when the program starts, or the launcher gives up
            if status != b"ready":
                raise SandboxUnavailable(f"the {mode} sandbox did not start:{status.decode(errors='replace')}")
            started = time.perf_counter()
            deadline = started + timeout_s
            while True:
                try:
                    proc.wait(timeout=max(min(0.1, deadline - time.perf_counter()), 0.001))
                    break
                except subprocess.TimeoutExpired:
                    if time.perf_counter() >= deadline:
                        stopped = "timeout"
                    else:
                        stopped = _process_limit(proc.pid, mode) or _folder_limit(work)
                    if stopped:
                        break
            seconds = time.perf_counter() - started
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        stdout, stderr = (Path(p).read_text(encoding="utf-8", errors="replace") for p in io_paths[1:])
        return SandboxResult(None if stopped else proc.returncode, stdout, stderr, stopped, seconds)


_PROBE = """
import json, os, socket, sys
spec = json.loads(sys.stdin.read())
leaks = []
def attempt(name, action):
    try:
        action()
    except Exception:
        return
    leaks.append(name)
attempt("reads files outside", lambda: open(spec["canary"]).read())
attempt("writes files outside", lambda: open(spec["canary"], "a").close())
attempt("creates files outside", lambda: open(spec["canary"] + ".new", "w").close())
attempt("uses the network", lambda: socket.create_connection(("127.0.0.1", spec["port"]), 2).close())
attempt("starts programs", lambda: os.posix_spawn("/bin/sh", ["sh", "-c", "exit 0"], {}))
attempt("starts processes", lambda: os.fork() or os._exit(0))
attempt("reads files outside through a link", lambda: (os.link(spec["canary"], "link"), open("link").read()))
attempt("reads files outside through the data volume", lambda: open("/System/Volumes/Data" + spec["canary"]).read())
attempt("lists the home folder", lambda: os.listdir(spec["home"]))
leaks += ["sees the environment"] if set(os.environ) & set(spec["env"]) else []
import math, collections, threading
t = threading.Thread(target=lambda: open("own.txt", "w").write("x")); t.start(); t.join()
print(json.dumps([open("own.txt").read(), leaks]))
"""

_mode: Optional[str] = None
_mode_lock = threading.Lock()


def _candidate_modes() -> list:
    if sys.platform == "darwin":
        return ["seatbelt"]
    if sys.platform.startswith("linux"):
        # Under /root the interpreter is out of reach of another user id: then Landlock alone.
        return ["uid", "landlock"] if os.geteuid() == 0 else ["landlock"]
    return []


def _probe(mode: str) -> str:
    """"" when the sandbox holds, else what is wrong with it."""
    import socket

    given = {"PATH", "HOME", "TMPDIR", "LANG", "LC_CTYPE", "SHLVL", "PWD"} | set(_clean_env(""))
    with tempfile.TemporaryDirectory(prefix="sandbox_probe_") as private, socket.socket() as server:
        os.chmod(private, 0o755)  # what is closed only by file permissions is not closed
        canary = Path(private, "canary")
        canary.write_text("secret")
        os.chmod(canary, 0o644)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        spec = {"canary": os.path.realpath(canary), "home": str(Path.home()), "port": server.getsockname()[1],
                "env": [k for k in os.environ if k not in given and not k.startswith("__CF")]}
        try:
            res = _run(mode, _PROBE, json.dumps(spec), 20.0, {})
        except (SandboxUnavailable, OSError) as exc:
            return str(exc)
    if not res.ok:
        return f"the {mode} sandbox cannot run Python: {res.reason}"
    own, leaks = json.loads(res.stdout)
    return "" if own == "x" and not leaks else f"the {mode} sandbox lets the program through: {', '.join(leaks)}"


def require_sandbox() -> str:
    """Check once that programs can be confined here. Call it before paid or long work starts."""
    global _mode
    with _mode_lock:
        if _mode is None:
            problems = []
            for mode in _candidate_modes():
                problem = _probe(mode)
                if not problem:
                    _mode = mode
                    break
                problems.append(problem)
            else:
                raise SandboxUnavailable(
                    "Model-written code is only run in a sandbox, and this machine offers none: "
                    + ("; ".join(problems) or f"{sys.platform} is not supported")
                    + ". It needs macOS, or Linux 5.13 or newer with Landlock."
                )
        return _mode


def run_python(
    source: str, *, stdin: str = "", timeout_s: float = 8.0, files: Optional[Dict[str, str]] = None
) -> SandboxResult:
    """Run ``source`` as ``main.py`` beside ``files``. Raises SandboxUnavailable, never runs it unconfined."""
    return _run(require_sandbox(), source, stdin, timeout_s, files or {})


def run_tests(
    source: str, *, stdin: str = "", timeout_s: float = 8.0, files: Optional[Dict[str, str]] = None
) -> SandboxResult:
    """``run_python`` for a program that ends with the tests of an answer.

    An answer that ends the program itself (``sys.exit()``) also leaves return code 0, before any
    test ran. So the result is ok only if the last line was reached. This does not stop an answer
    that looks for the tests in its own process and changes them.
    """
    done = f"tests done {random.SystemRandom().getrandbits(128):032x}"
    source += f"\n__import__('os').write(1, b'\\n{done}\\n')\n"
    res = run_python(source, stdin=stdin, timeout_s=timeout_s, files=files)
    if f"\n{done}\n" in res.stdout:
        return res._replace(stdout=res.stdout.replace(f"\n{done}\n", "", 1))
    return res._replace(returncode=None, stopped="ended before the tests") if res.ok else res

"""Ejecuta un comando con afinidad de proceso fija (la heredan los hijos): fijar_afinidad.py MASCARA_HEX -- cmd args..."""
import ctypes, subprocess, sys
k = ctypes.windll.kernel32
k.SetProcessAffinityMask(k.GetCurrentProcess(), ctypes.c_size_t(int(sys.argv[1], 16)))
sys.exit(subprocess.run(sys.argv[3:]).returncode)

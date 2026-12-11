"""Real-time multimodal voice agent backend."""

# Windows DLL load order matters: sherpa-onnx ships its own (older) onnxruntime.dll. If it is loaded
# first, onnxruntime-genai fails with "DLL initialization routine failed". Importing
# onnxruntime-genai first makes every package share the newer runtime, which is backward compatible.
try:  # pragma: no cover - environment specific
    import onnxruntime_genai  # noqa: F401
    import onnxruntime  # noqa: F401
except ImportError:
    pass

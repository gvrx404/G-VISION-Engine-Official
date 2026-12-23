# Portable release packaging

Build the runtime for your target first. Create a package in a new directory
with the executable and the project's assets.

```powershell
python tools/release/package.py pack --binary target/release/gv-server.exe --assets assets --output releases/game-0.1.0 --version 0.1.0
python tools/release/package.py verify releases/game-0.1.0
```

The manifest records SHA-256 checksums for the executable and every packaged
asset. Verification rejects missing, modified and extra files. The tool does
not compile the runtime, sign releases or validate execution on a target
machine. Run a platform smoke test on the packaged executable before shipping.

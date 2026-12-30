"""The estimator used for the held-out test on the TII Racing drone-racing dataset.

The code, settings and evaluation plan were hashed before any held-out flight was scored;
`results/freeze.sha256` lists the hashes and names of those original files. The files here are a
later copy for publication. They were renamed, reformatted and documented, unused functions were
removed, and data folders are now set in `paths.py`. The hashes of these files therefore differ from
the frozen ones, while the numerical results do not: the README says how to check this.

Modules
-------
paths
    Folders and flight names.
tiidata
    Download of single files from the dataset.
track
    Feature tracks from a flight video.
camera
    Lens calibration, image motion caused by camera rotation, and frame times.
core
    Least squares over smooth camera rotation, track drift and one vibration tone.
blocks
    The same least squares for every 83 ms block and trial frequency of a flight.
track_freq
    Evidence for a tone, and the most probable speed track.
readout
    Rolling-shutter readout time from slow camera motion.
baselines
    Simpler estimators that use the same tracks.
reference
    Accelerometer and motor-command references. The only module that reads sensor files.
score
    Rules for comparing an estimate with the references.
"""

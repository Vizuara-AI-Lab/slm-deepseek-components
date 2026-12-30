"""Execute the notebook end to end on one Modal T4 and save the executed copy locally.

Run: modal run modal_run.py
Cost guard: the function is killed after 2 hours (T4 at $0.59/h, so at most about $1.30).
"""
from pathlib import Path

import modal

HERE = Path(__file__).parent
NB_NAME = "tinystories_deepseek_components.ipynb"
TIMEOUT_S = 2 * 60 * 60

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "datasets==5.2.0", "tokenizers==0.22.2", "matplotlib", "numpy",
                 "nbconvert", "nbformat", "ipykernel")
    .add_local_file(HERE / NB_NAME, f"/work/{NB_NAME}")
)
app = modal.App("slm-deepseek-components", image=image)


@app.function(gpu="T4", timeout=TIMEOUT_S)
def execute(smoke: bool = False) -> dict:
    import os
    import subprocess

    cmd = ["jupyter", "nbconvert", "--to", "notebook", "--execute",
           f"--ExecutePreprocessor.timeout={TIMEOUT_S}", "--output", "executed.ipynb", NB_NAME]
    env = {**os.environ, "SMOKE": "1" if smoke else "0"}
    proc = subprocess.run(cmd, cwd="/work", capture_output=True, text=True, env=env)
    out = {"returncode": proc.returncode, "log": proc.stderr[-4000:]}
    for name in ("executed.ipynb", "out/results.json"):
        path = Path("/work") / name
        out[name] = path.read_text() if path.exists() else None
    return out


@app.local_entrypoint()
def main(smoke: bool = False):
    res = execute.remote(smoke)
    print(res["log"])
    dest = HERE / ("runs_smoke" if smoke else "runs")
    dest.mkdir(exist_ok=True)
    for name in ("executed.ipynb", "out/results.json"):
        if res[name] is not None:
            (dest / Path(name).name).write_text(res[name])
            print("saved", dest / Path(name).name)
    if res["returncode"] != 0:
        raise SystemExit(f"notebook failed with code {res['returncode']}")

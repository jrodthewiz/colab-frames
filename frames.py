"""Batch WebGL2 captures on one disposable Google Colab GPU."""
import argparse
import base64
import hashlib
from importlib.metadata import version
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import sys
import threading
import time
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
LIMIT = 8 << 20
clock = time.monotonic


class Failure(Exception):
    """A message safe to show without printing a proxy URL or a token."""


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def event(**data):
    print(json.dumps(data, separators=(",", ":")), file=sys.stderr, flush=True)


def inputs(shader, size, times):
    if not re.fullmatch(r"\d{2,4}x\d{2,4}", size):
        raise Failure("Use WIDTHxHEIGHT, e.g. 640x360.")
    w, h = map(int, size.split("x"))
    try:
        stamps = [float(t) for t in times.split(",")]
    except ValueError:
        raise Failure("Use comma-separated times in seconds, e.g. 0,0.65,1.3.") from None
    if not (16 <= w <= 1920 and 16 <= h <= 1080 and 1 <= len(stamps) <= 6
            and w * h * len(stamps) <= 2_200_000
            and all(math.isfinite(t) and 0 <= t <= 3600 for t in stamps)):
        raise Failure("Use 1–6 times in [0,3600], at most 1920x1080 and 2.2M total pixels.")
    if not shader.is_file() or shader.stat().st_size > 64 * 1024:
        raise Failure("Expected one .frag source file up to 64 KiB.")
    source = shader.read_text(encoding="utf-8-sig")
    if shader.suffix != ".frag" or not re.search(r"\bvoid\s+mainImage\s*\(", source):
        raise Failure("Expected a .frag with a mainImage function.")
    return dict(width=w, height=h, times=stamps, shader=source,
                shader_sha256=digest(source.encode()), smoke=shader.resolve() == HERE / "orbit.frag")


def verify(data, job):
    if len(data) > LIMIT:
        raise Failure("Result exceeded the transfer limit.")
    names = [f"frame-{i:02}.png" for i in range(len(job["times"]))]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist()) != sorted([*names, "report.json"]):
            raise Failure("Unexpected result members.")
        if sum(f.file_size for f in z.infolist()) > LIMIT:
            raise Failure("Expanded result too large.")
        report = json.loads(z.read("report.json"))
        if any(report[k] != job[k] for k in ("width", "height", "times", "shader_sha256")):
            raise Failure("Result does not match requested shader, size or times.")
        renderer = report["renderer"].lower()
        if ("nvidia" not in renderer or job["gpu"].lower() not in renderer
                or re.search("swiftshader|llvmpipe|software|lavapipe", renderer)
                or not report["repeat_equal"]):
            raise Failure("Hardware or repeatability check failed.")
        if len(report["frames"]) != len(names):
            raise Failure("Frame count mismatch.")
        for name, entry in zip(names, report["frames"]):
            png = z.read(name)
            if (not png.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                    or png[16:24] != struct.pack(">II", job["width"], job["height"])
                    or not png.endswith(b"\0\0\0\0IEND\xaeB\x60\x82")
                    or entry["name"] != name or digest(png) != entry["sha256"]):
                raise Failure("Failed PNG verification for " + name)
        if job["smoke"] and len(set(job["times"])) > 1:
            if len({f["sha256"] for f in report["frames"]}) < 2:
                raise Failure("Animated fixture is frozen.")
        baseline = HERE/"reference"/"report.json"
        reference = json.loads(baseline.read_bytes()) if baseline.is_file() else {}
        if all(reference.get(k) == job[k] for k in ("shader_sha256","width","height","times","gpu")):
            report["reference_match"] = [f["sha256"] for f in report["frames"]] == [
                f["sha256"] for f in reference["frames"]]
        return report


def release(client, endpoint):
    for delay in (0, 1, 2, 4, 6):
        time.sleep(delay)
        try:
            if delay in (0, 4):
                try:
                    client.unassign(endpoint)
                except Exception:
                    pass  # A disconnected POST can still have succeeded.
            active = client.list_assignments()
            if all(a.endpoint != endpoint for a in active):
                return len(active)
        except Exception:
            continue
    raise Failure("STOP UNCONFIRMED. Check colab sessions manually.")


def dispatch(assignment, alias, job, worker, validate=verify):
    from colab_cli.runtime import ColabRuntime
    import requests

    proxy = assignment.runtime_proxy_info
    rt = ColabRuntime(proxy.url, proxy.token, session_name=alias)
    # One message in, one archive out. The VM-side timer survives a dropped client.
    bootstrap = f"""
import subprocess, sys, pathlib, hashlib, os
from google.colab import runtime
assert os.getenv("TBE_RUNTIME_ADDR") and callable(runtime.unassign)
watch = 'import time; time.sleep(210); from google.colab import runtime; runtime.unassign()'
subprocess.Popen([sys.executable,'-c',watch], start_new_session=True, stdin=subprocess.DEVNULL,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
root = pathlib.Path('/content/{alias}')
root.mkdir()
src = {worker!r}
assert hashlib.sha256(src.encode()).hexdigest() == {digest(worker.encode())!r}
(root/'render.py').write_text(src)
p = subprocess.run([sys.executable, '-u', 'render.py'], input={json.dumps(job)!r},
                   text=True, capture_output=True, timeout=165, cwd=root)
print(p.stdout[-2400:])
if p.returncode:
    print(p.stderr[-1500:])
    raise RuntimeError('remote renderer failed')
print('RESULT',hashlib.sha256((root/'result.zip').read_bytes()).hexdigest())
"""
    started = clock()
    try:
        outputs = rt.execute_code(bootstrap, timeout=180)
        text = "".join(o["text"] for o in outputs if o["output_type"] == "stream")
        match = re.search(r"RESULT ([0-9a-f]{64})", text)
        if not match or any(o["output_type"] == "error" for o in outputs):
            errors = [o["ename"] for o in outputs if o["output_type"] == "error"]
            raise Failure("Remote render failed " + str(errors))
        rtt = round(clock()-started, 3)
        event(remote_roundtrip_s=rtt)
        start_get = clock()
        # ContentsClient 0.8.0 uses this same GET with no network timeout.
        response = requests.get(proxy.url.rstrip("/") + "/api/contents/content/" + alias + "/result.zip",
            params={"authuser":"0","colab-runtime-proxy-token":proxy.token},
            timeout=(5, 20), allow_redirects=False)
        response.raise_for_status()
        node = response.json()
        if node.get("format") != "base64" or len(node["content"]) > LIMIT * 1.4:
            raise Failure("Unexpected archive response.")
        data = base64.b64decode(node["content"])
        if digest(data) != match[1]:
            raise Failure("Result SHA-256 mismatch.")
        result = validate(data, job)
        result.update(remote_roundtrip_s=rtt, download_verify_s=round(clock()-start_get, 3),
                      transfer_bytes=len(data))
        event(download_verify_s=result["download_verify_s"], transfer_bytes=len(data))
        return data, result
    finally:
        rt.stop()


def sample_usage(client, done, samples, start):
    """Sample the account while work runs. Never wait on a rented VM for billing."""
    while not done.wait(10):
        try:
            usage = client.get_consumption_user_info()
            samples.append(dict(at_s=round(clock()-start, 3), units=usage.paid_compute_units_balance,
                                active=usage.assignments_count, cu_per_hr=usage.consumption_rate_hourly))
        except Exception:
            return


def estimate_cu(samples, duration):
    rates = [s["cu_per_hr"] for s in samples if s["active"] == 1 and s["cu_per_hr"] and s["cu_per_hr"] > 0]
    return round(sum(rates) / len(rates) * duration / 3600, 6) if rates else None


def run(client, state, job, worker, validate=verify):
    from colab_cli.client import Accelerator, Variant
    from colab_cli.state import SessionState

    before = client.get_consumption_user_info()
    active = client.list_assignments()
    event(active=len(active))
    if active or before.paid_compute_units_balance <= 0:
        raise Failure("Need an idle account with existing Colab units.")
    notebook = uuid.uuid4()
    alias = "frames-" + notebook.hex[:12]
    gpu = Accelerator(job["gpu"])
    start = clock()
    owner = "colab-frames"
    done, samples = threading.Event(), []
    event(owner=owner, alias=alias, requested=gpu.value)
    try:
        assignment = client.assign(notebook, variant=Variant.GPU, accelerator=gpu)
    except (Exception, KeyboardInterrupt):
        # Look up this exact notebook after an ambiguous response, never assign again.
        from colab_cli.client import Assignment
        existing = client._get_assignment(notebook, Variant.GPU, gpu)
        if isinstance(existing, Assignment):
            event(recovered=True, remaining=release(client, existing.endpoint))
        raise
    endpoint = assignment.endpoint
    registered = False
    try:
        allocated = round(clock()-start, 3)
        event(allocation_s=allocated)
        proxy = assignment.runtime_proxy_info
        state.store.add(SessionState(name=alias, endpoint=endpoint, url=proxy.url,
            token=proxy.token, token_expires_at=proxy.expires_at(), variant=Variant.GPU.value,
            accelerator=gpu.value, machine_shape="STANDARD"))
        registered = True
        sampler = threading.Thread(target=sample_usage, args=(client, done, samples, start), daemon=True)
        sampler.start()
        data, report = dispatch(assignment, alias, job, worker, validate)
    finally:
        done.set()
        stop = clock()
        count = release(client, endpoint)
        elapsed = round(clock() - start, 3)
        release_s = round(clock()-stop, 3)
        # Leave useful cost evidence even if the renderer or validation failed.
        event(released=True, remaining=count, release_s=release_s,
              allocation_through_release_s=elapsed, estimated_cu=estimate_cu(samples,elapsed))
        if registered:
            state.store.remove(alias)
    report.update(released=True, allocation_s=allocated, allocation_through_release_s=elapsed,
                  release_s=release_s, colab_cli=version("google-colab-cli"),
                  archive_sha256=digest(data), worker_sha256=digest(worker.encode()))
    return data, report


def offline():
    """Replay both measurements with the three saved files, without a runtime."""
    root = HERE / "reference"
    job = inputs(HERE / "orbit.frag", "640x360", "0,0.65,1.3")
    job["gpu"] = "T4"
    for name in ("report.json", "repeat.json"):
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr("report.json", (root / name).read_bytes())
            for index in range(3):
                frame = f"frame-{index:02}.png"
                archive.writestr(frame, (root / frame).read_bytes())
        result = verify(bundle.getvalue(), job)
        if not result["reference_match"] or not result["released"]:
            raise Failure("Reference run incomplete.")
        print(f"{name:14}  T4  3/3 PNGs match  {result['allocation_through_release_s']:.3f}s including shutdown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["verify", "check", "render"])
    parser.add_argument("--size", default="640x360")
    parser.add_argument("--times", default="0,0.65,1.3")
    parser.add_argument("--shader", type=Path, default=HERE/"orbit.frag")
    parser.add_argument("--out", type=Path, help="New output directory for a live render")
    args = parser.parse_args()
    if args.operation == "verify":
        return offline()
    if args.operation == "render" and (not args.out or args.out.exists()):
        parser.error("Live rendering requires --out pointing to a new directory.")
    job = inputs(args.shader, args.size, args.times)
    job["gpu"] = "T4"
    worker = (HERE/"render.py").read_text(encoding="utf-8")
    compile(worker, "render.py", "exec")
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0", COLAB_CLI_REQUEST_TIMEOUT="60")
    logging.disable(logging.CRITICAL)
    from colab_cli.common import State
    state = State()
    if args.operation == "check":
        usage = state.client.get_consumption_user_info()
        print(json.dumps({"has_units": usage.paid_compute_units_balance > 0,
                          "idle": not state.client.list_assignments()}))
        return
    args.out.mkdir(parents=True, exist_ok=False)
    data, report = run(state.client, state, job, worker)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in report["frames"]:
            with (args.out / entry["name"]).open("xb") as file:
                file.write(archive.read(entry["name"]))
    with (args.out / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Failure as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}. Check dependencies, colab usage and colab sessions.")

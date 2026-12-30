"""Runs only inside the disposable Linux Colab runtime, as a child of the notebook."""
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes.util
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

from PIL import Image, ImageChops, ImageStat

PLAYWRIGHT = "1.56.0"
clock = time.perf_counter
# Exact Ubuntu 24.04 amd64 packages in NVIDIA's CUDA repository. Never
# replace the kernel driver or install a different version into Colab.
NVIDIA = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
DRIVERS = {
    "580.82.07": {
        "gl": "57357a4fe940462aa14866a282d5085976f313637fd240baca8b99956b9cd627",
        "gpucomp": "9bcfc0a0a9effb8f5ae06f49e7b523e74da4e55fe413f15b2dad1651ae4bae81",
    },
}


def command(*args, timeout=45):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(args[0] + " failed: " + p.stdout[-700:])
    return p.stdout.strip()


def vulkan(driver):
    icds = [p for d in ("/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d")
            for p in Path(d).glob("*nvidia*.json")]
    library = ctypes.util.find_library("EGL_nvidia")
    if not library:
        if driver not in DRIVERS or 'VERSION_ID="24.04"' not in Path("/etc/os-release").read_text():
            raise RuntimeError("No matching NVIDIA user libraries pinned for " + driver)
        for kind, expected in DRIVERS[driver].items():
            name = f"libnvidia-{kind}-{driver.split('.')[0]}_{driver}-0ubuntu1_amd64.deb"
            with urllib.request.urlopen(NVIDIA + name, timeout=30) as src, open(name, "xb") as out:
                shutil.copyfileobj(src, out)
            with open(name, "rb") as pkg:
                if hashlib.file_digest(pkg, "sha256").hexdigest() != expected:
                    raise RuntimeError("NVIDIA package checksum mismatch")
            command("dpkg-deb", "-x", name, "nv")
        lib = str(Path("nv/usr/lib/x86_64-linux-gnu").resolve())
        os.environ["LD_LIBRARY_PATH"] = lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        library = f"{lib}/libEGL_nvidia.so.{driver}"
        icds = []
    if not icds:
        icd = Path("nvidia.json").resolve()
        icd.write_text(json.dumps({"file_format_version":"1.0.0",
                                   "ICD":{"library_path":library, "api_version":"1.3.0"}}))
        icds.append(icd)
    return icds[0]


def install_browser():
    chrome = shutil.which("google-chrome")
    command(sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
            "--disable-pip-version-check", "--target", "pw", "playwright==" + PLAYWRIGHT)
    folder = str(Path("pw").resolve())
    sys.path.insert(0, folder)
    if not chrome:
        os.environ["PYTHONPATH"] = folder
        command(sys.executable, "-m", "playwright", "install", "--only-shell", "chromium",
                timeout=75)
    return chrome


def system_libraries():
    packages = ["libatk1.0-0t64", "libatk-bridge2.0-0t64", "libatspi2.0-0t64",
                "libxcomposite1", "libxdamage1", "libvulkan1", "vulkan-tools",
                "libx11-xcb1", "libxcb-dri3-0", "libxcb-present0", "libxcb-randr0", "libxcb-sync1",
                "libxshmfence1", "libxcb-glx0", "libwayland-client0", "libegl1", "libglx0"]
    cmd = ["apt-get", "-qq", "-y", "--no-install-recommends", "install", *packages]
    try:
        command(*cmd)
    except RuntimeError:
        command("apt-get", "-qq", "update")
        command(*cmd)


def prepare(gpu):
    hw = command("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader,nounits", timeout=8)
    print("nvidia-smi:", hw)
    if len(hw.splitlines()) != 1 or not re.search(r"\b" + gpu + r"\b", hw.split(",")[0]):
        raise RuntimeError("Unexpected physical device")
    if shutil.disk_usage(".").free < 2 << 30:
        raise RuntimeError("Need 2 GiB free on the VM.")
    os.environ["DEBIAN_FRONTEND"] = "noninteractive"
    timings = {}
    def timed(key, fn, *args):
        start = clock()
        value = fn(*args)
        timings[key] = round(clock()-start, 3)
        return value

    with ThreadPoolExecutor(max_workers=3) as pool:
        browser = pool.submit(timed, "chromium", install_browser)
        libraries = pool.submit(timed, "system_libraries", system_libraries)
        icd = timed("nvidia", vulkan, hw.split(",")[1].strip())
        libraries.result()
        os.environ["VK_ICD_FILENAMES"] = os.environ["VK_DRIVER_FILES"] = str(icd)
        summary = command("vulkaninfo", "--summary", timeout=10)
        devices = [line.split("=",1)[-1].strip() for line in summary.splitlines() if "deviceName" in line]
        if not any(gpu in name for name in devices):
            raise RuntimeError(f"Wrong Vulkan device: {devices}")
        return hw, browser.result(), devices, timings


DRAW = r"""
({width, height, shader, times, gpu}) => {
    const canvas = document.createElement('canvas');
    canvas.width = width; canvas.height = height;
    const gl = canvas.getContext('webgl2', {alpha:false, antialias:false, preserveDrawingBuffer:true});
    if (!gl) throw Error("WebGL2 unavailable");
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    if (!info) throw Error("No unmasked GPU evidence");
    const renderer = gl.getParameter(info.UNMASKED_RENDERER_WEBGL);
    if (!/NVIDIA/i.test(renderer) || !renderer.includes(gpu) || /swiftshader|llvmpipe|software|lavapipe/i.test(renderer))
        throw Error("Wrong renderer: " + renderer);
    const program = gl.createProgram();
    function attach(stage, src) {
        const handle = gl.createShader(stage);
        gl.shaderSource(handle, '#version 300 es\n' + src);
        gl.compileShader(handle);
        if (!gl.getShaderParameter(handle,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(handle));
        gl.attachShader(program,handle);
    }
    attach(gl.VERTEX_SHADER, 'void main(){gl_Position=vec4(vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.,0.,1.);}');
    attach(gl.FRAGMENT_SHADER, 'precision highp float;\nuniform float iTime;\nuniform vec3 iResolution;\nout vec4 colorOut;\n'
        + shader + '\nvoid main(){mainImage(colorOut, gl_FragCoord.xy);}');
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.uniform3f(gl.getUniformLocation(program, 'iResolution'),width,height,1);
    const t = gl.getUniformLocation(program, 'iTime');
    const images = [], drawReadMs = [];
    const pixels = new Uint8Array(width*height*4);
    for (const seconds of [times[0], ...times]) {
        const start = performance.now();
        gl.uniform1f(t, seconds);
        gl.drawArrays(gl.TRIANGLES,0,3);
        gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
        drawReadMs.push(Math.round((performance.now()-start)*100)/100);
        if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error("Draw/readback failed");
        images.push(canvas.toDataURL('image/png').split(',')[1]);
    }
    if (images.shift() !== images[0]) throw Error('Repeated draw changed');
    return {renderer, version:gl.getParameter(gl.VERSION), images, drawReadMs};
}
"""


def render(job, chrome):
    from playwright.sync_api import sync_playwright
    flags = ["--enable-gpu", "--use-gl=angle", "--use-angle=vulkan", "--enable-features=Vulkan",
             "--disable-vulkan-surface", "--ignore-gpu-blocklist", "--disable-software-rasterizer"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chrome, args=flags,
                                     ignore_default_args=["--enable-unsafe-swiftshader"], timeout=22000)
        try:
            page = browser.new_page()
            page.route("**/*", lambda route: route.abort())
            out = page.evaluate(DRAW, job)
            out.update(chromium=browser.version, playwright=PLAYWRIGHT)
            return out
        finally:
            browser.close()


def main():
    job = json.load(sys.stdin)
    if hashlib.sha256(job["shader"].encode()).hexdigest() != job["shader_sha256"]:
        raise RuntimeError("Shader checksum mismatch")
    start = clock()
    hardware, chrome, devices, timings = prepare(job["gpu"])
    ready = clock()
    result = render(job, chrome)
    rendered = clock()
    raws = result.pop("images")
    result.update({k:v for k,v in job.items() if k != "shader"})
    result.update(hardware=hardware, vulkan_devices=devices, parallel_setup_s=timings,
                  repeat_equal=True, frames=[], setup_s=round(ready-start,3),
                  browser_and_batch_s=round(rendered-ready,3))
    first = None
    with zipfile.ZipFile("result.zip", "x") as archive:
        for i, raw in enumerate(raws):
            buf = io.BytesIO()
            image = Image.open(io.BytesIO(base64.b64decode(raw, validate=True))).convert("RGB")
            if image.size != (job["width"], job["height"]):
                raise RuntimeError("Wrong image size")
            if first is None:
                first = image
            deviation = max(ImageStat.Stat(image).stddev)
            if deviation < 1:
                raise RuntimeError("Blank frame")
            change = sum(ImageStat.Stat(ImageChops.difference(image, first)).mean)/3
            image.save(buf, format="PNG", compress_level=3)
            png = buf.getvalue()
            name = f"frame-{i:02}.png"
            result["frames"].append(dict(name=name, sha256=hashlib.sha256(png).hexdigest(),
                rgb_mae_from_first=round(change,3), bytes=len(png), max_channel_sd=round(deviation,2)))
            archive.writestr(name, png)
        result["encode_check_s"] = round(clock()-rendered, 3)
        archive.writestr("report.json", json.dumps(result, indent=2))
    if Path("result.zip").stat().st_size > 8 << 20:
        raise RuntimeError("Transfer over budget")


if __name__ == "__main__":
    main()

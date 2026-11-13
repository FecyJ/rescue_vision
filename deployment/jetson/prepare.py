"""Build a staged Jetson driver bundle without installing or opening devices."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess


CAM0 = "/bus@0/cam_i2cmux/i2c@0"
CAM1 = "/bus@0/cam_i2cmux/i2c@1"
SENSOR = CAM1 + "/imx708@1a"
REFERENCE = CAM1 + "/rbpcv2_imx219_c@10"
NEAR = CAM0 + "/rbpcv2_imx219_a@10"
DRIVER_NODE = "/tegra-camera-platform/modules/module1/drivernode0"
REFERENCE_OVERLAY = Path("/boot/tegra234-p3767-camera-p3768-imx219-dual.dtbo")
TARGETS = {
    "R36.4.3": ("0005", "/boot/dtb/kernel_tegra234-p3768-0000+p3767-0005-nv-super.dtb"),
    "R36.4.4": ("0003", "/boot/tegra234-p3768-0000+p3767-0003-nv-super.dtb"),
}


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def property_value(dtb: Path, node: str, prop: str, kind: str = "s") -> str:
    return run("fdtget", "-t", kind, str(dtb), node, prop)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def i2c_bus_for_node(node: str, root: Path = Path("/sys/bus/i2c/devices")) -> int:
    matches = []
    for candidate in root.glob("i2c-*/of_node"):
        if candidate.resolve().as_posix().endswith("/base" + node):
            matches.append(int(candidate.parent.name[4:]))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one firmware I2C bus for {node}, got {matches}")
    return matches[0]


def verify_graph(dtb: Path) -> dict:
    if property_value(dtb, REFERENCE, "status") != "disabled":
        raise ValueError("CAM1 IMX219 must be disabled before assigning IMX708")
    for node in (SENSOR, NEAR):
        properties = run("fdtget", "-p", str(dtb), node).splitlines()
        # DT status is optional: absent means enabled, as in NVIDIA's IMX219.
        if "status" in properties and property_value(dtb, node, "status") not in {"okay", "ok"}:
            raise ValueError(f"Expected active sensor {node}")
    endpoint = SENSOR + "/ports/port@0/endpoint"
    peer = int(property_value(dtb, endpoint, "remote-endpoint", "x"), 16)
    csi = property_value(dtb, "/__symbols__", "rbpcv2_imx219_csi_in1")
    if peer != int(property_value(dtb, csi, "phandle", "x"), 16):
        raise ValueError("IMX708 does not link to the existing CAM1 CSI endpoint")
    if int(property_value(dtb, csi, "remote-endpoint", "x"), 16) != int(property_value(dtb, endpoint, "phandle", "x"), 16):
        raise ValueError("CAM1 CSI link is not reciprocal")
    if property_value(dtb, endpoint, "port-index", "i") != "2":
        raise ValueError("CAM1 IMX708 must use CSI port-index 2")
    for mode in ("mode0", "mode1"):
        for prop, expected_value in (("tegra_sinterface", "serial_c"), ("lane_polarity", "0"), ("num_lanes", "2")):
            actual = property_value(dtb, SENSOR + "/" + mode, prop)
            if actual != expected_value:
                raise ValueError(f"CAM1 {mode}/{prop}: {actual} != {expected_value}")
    near_endpoint = NEAR + "/ports/port@0/endpoint"
    near_csi = property_value(dtb, "/__symbols__", "rbpcv2_imx219_csi_in0")
    for first, second in ((near_endpoint, near_csi), (near_csi, near_endpoint)):
        if property_value(dtb, first, "remote-endpoint", "x") != property_value(dtb, second, "phandle", "x"):
            raise ValueError("Retained CAM0 IMX219 CSI link is not reciprocal")
    expected = {"mode0": ("4608", "2592", "15648", "180000000"),
                "mode1": ("2304", "1296", "7824", "180000000")}
    for mode, values in expected.items():
        actual = tuple(property_value(dtb, SENSOR + "/" + mode, prop)
                       for prop in ("active_w", "active_h", "line_length", "pix_clk_hz"))
        if actual != values:
            raise ValueError(f"{mode} register timing mismatch: {actual} != {values}")
    return {"camera0": NEAR, "camera1": SENSOR,
            "cam1_csi_interface": "serial_c", "cam1_lane_polarity": "0",
            "cam1_graph_reciprocal": True, "mode1": list(expected["mode1"])}


def configure_sensor_lookup(overlay: Path, reference: Path, l4t: str, cam1_bus: int) -> None:
    overlay_node = "/fragment@3/__overlay__/drivernode0"
    if l4t == "R36.4.3":
        run("fdtput", "-t", "s", str(overlay), overlay_node, "devname", f"imx708 {cam1_bus}-001a")
    else:
        properties = run("fdtget", "-p", str(reference), DRIVER_NODE).splitlines()
        if "devname" in properties:
            raise ValueError("R36.4.4 reference sensor lookup unexpectedly includes devname")
        run("fdtput", "-d", str(overlay), overlay_node, "devname")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New empty build directory")
    parser.add_argument("--base-dtb", type=Path, help="Defaults to the base DTB for the running BSP")
    parser.add_argument("--reference-overlay", type=Path, default=REFERENCE_OVERLAY)
    parser.add_argument("--isp-sample", type=Path, help="Optional pinned upstream IMX708 NITO, staged only")
    args = parser.parse_args()
    release = Path("/etc/nv_tegra_release").read_text()
    l4t = next((version for version in TARGETS
                if release.startswith("# R36 ") and f"REVISION: {version[4:]}," in release), None)
    kernel = platform.release()
    if kernel != "5.15.148-tegra" or l4t is None:
        parser.error(f"Expected L4T R36.4.3 or R36.4.4 / 5.15.148-tegra, got {release.splitlines()[0]} / {kernel}")
    module_id, default_base_dtb = TARGETS[l4t]
    base_dtb = args.base_dtb or Path(default_base_dtb)
    compatible = property_value(base_dtb, "/", "compatible")
    if f"nvidia,p3768-0000+p3767-{module_id}-super" not in compatible.split():
        parser.error(f"Expected P3768/P3767-{module_id} Super base DTB for {l4t}, got {compatible}")
    source = Path(__file__).resolve().parent
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    boot_files = [Path("/boot/Image"), Path("/boot/extlinux/extlinux.conf"), base_dtb, args.reference_overlay]
    before = {str(p): sha256(p) for p in boot_files}
    shutil.copytree(source / "imx708", out / "imx708",
        ignore=shutil.ignore_patterns("*.o", "*.ko", "*.mod", "*.mod.c", ".*.cmd", "Module.symvers", "modules.order", "timing_test"))
    with (out / "build.log").open("w") as log:
        subprocess.run(["make", "-C", str(out / "imx708"), "-j2"], check=True, stdout=log, stderr=subprocess.STDOUT)
        subprocess.run(["make", "-C", str(out / "imx708"), "check"], check=True, stdout=log, stderr=subprocess.STDOUT)
    reference = out / "reference-dual.dtb"
    run("fdtoverlay", "-i", str(base_dtb), "-o", str(reference), str(args.reference_overlay))
    # The routing and reset line are inherited from the actual installed NVIDIA
    # overlay, never from a community board's cable-specific CSI workaround.
    if property_value(reference, REFERENCE, "reset-gpios", "x").split()[1:] != ["a0", "0"]:
        raise ValueError("CAM1 reset GPIO differs from the inspected reference board")
    for prop, value in (("tegra_sinterface", "serial_c"), ("num_lanes", "2")):
        if property_value(reference, REFERENCE + "/mode0", prop) != value:
            raise ValueError(f"CAM1 reference {prop} changed; review carrier routing")
    reference_mode = REFERENCE + "/mode0"
    reference_properties = run("fdtget", "-p", str(reference), reference_mode).splitlines()
    if "lane_polarity" in reference_properties and property_value(reference, reference_mode, "lane_polarity") != "0":
        raise ValueError("CAM1 reference lane polarity changed; review carrier routing")
    overlay = out / "imx219-cam0-imx708-cam1.dtbo"
    with (out / "dtc.log").open("w") as log:
        subprocess.run(["dtc", "-@", "-I", "dts", "-O", "dtb", "-o", str(overlay),
                        str(source / "imx219-cam0-imx708-cam1.dts")], check=True, stderr=log)
    cam1_bus = i2c_bus_for_node(CAM1)
    configure_sensor_lookup(overlay, reference, l4t, cam1_bus)
    merged = out / "rescue-imx219-imx708.dtb"
    run("fdtoverlay", "-i", str(reference), "-o", str(merged), str(overlay))
    graph = verify_graph(merged)
    graph["cam1_sensor_path"] = property_value(merged, DRIVER_NODE, "sysfs-device-tree")
    # Both sensors must retain their firmware port properties and references.
    for prop in ("reset-gpios",):
        if property_value(merged, NEAR, prop, "x") != property_value(reference, NEAR, prop, "x"):
            raise ValueError("The IMX219 CAM0 reset line changed")
    for mode in range(5):
        node = NEAR + f"/mode{mode}"
        for prop in ("active_w", "active_h", "tegra_sinterface", "line_length", "pix_clk_hz"):
            if property_value(merged, node, prop) != property_value(reference, node, prop):
                raise ValueError(f"The retained IMX219 mode changed: {node}/{prop}")
    modules = {}
    for name in ("nv_imx708", "dw9807-vcm"):
        module = out / "imx708" / (name + ".ko")
        vermagic = run("modinfo", "-F", "vermagic", str(module))
        if vermagic.split()[0] != kernel:
            raise ValueError(f"{module}: wrong kernel vermagic {vermagic}")
        modules[name] = {"sha256": sha256(module), "vermagic": vermagic,
                         "depends": run("modinfo", "-F", "depends", str(module))}
    for rule in ("99-rescue-stm32.rules", "99-rescue-focus.rules"):
        shutil.copyfile(source / rule, out / rule)
    shutil.copyfile(source / "rescue_imx708_cam1.isp", out / "rescue_imx708_cam1.isp")
    isp_sample = None
    if args.isp_sample is not None:
        expected = json.loads((source / "sources.json").read_text())["external_isp_sample"]
        if sha256(args.isp_sample) != expected["sha256"]:
            raise ValueError("ISP sample SHA256 does not match pinned upstream source")
        shutil.copyfile(args.isp_sample, out / "imx708.nito")
        isp_sample = {"sha256": expected["sha256"], "installed": False,
                      "validated_for_imx708_wide": False}
    if {str(p): sha256(p) for p in boot_files} != before:
        raise RuntimeError("Boot files changed while preparing software artifacts")
    source_files = [
        source / name for name in ("prepare.py", "imx219-cam0-imx708-cam1.dts",
                                   "99-rescue-stm32.rules", "99-rescue-focus.rules",
                                   "rescue_imx708_cam1.isp")
    ] + sorted(p for p in (source / "imx708").iterdir()
               if p.name == "Makefile" or (p.suffix in {".c", ".h"} and not p.name.endswith(".mod.c")))
    artifacts = [reference, overlay, merged, out / "99-rescue-stm32.rules",
                 out / "99-rescue-focus.rules", out / "rescue_imx708_cam1.isp"]
    report = {"l4t": l4t, "kernel": kernel, "base_compatible": compatible,
        "source_sha256": {str(p.relative_to(source)): sha256(p) for p in source_files},
        "artifact_sha256": {p.name: sha256(p) for p in artifacts},
        "toolchain": {"cc": run("cc", "-dumpfullversion"), "dtc": run("dtc", "--version"),
                      "kernel_symvers_sha256": sha256(Path("/lib/modules") / kernel / "build/Module.symvers"),
                      "nvidia_oot_symvers_sha256": sha256(Path("/usr/src/nvidia/nvidia-oot/Module.symvers"))},
        "boot_files_unchanged": before, "graph": graph, "modules": modules,
        "cam1_firmware_bus": cam1_bus, "merged_dtb_sha256": sha256(merged),
        "stage_only": True, "hardware_tested": False, "isp_sample": isp_sample,
        "isp_override": {"filename": "rescue_imx708_cam1.isp",
                         "sha256": sha256(out / "rescue_imx708_cam1.isp"), "installed": False},
        "not_performed": ["module load", "boot changes", "reboot", "sensor open", "UART open", "motion", "ISP tuning", "autofocus algorithm"]}
    (out / "build-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

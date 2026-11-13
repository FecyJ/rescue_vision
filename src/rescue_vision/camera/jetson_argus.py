"""Child process that sends each BGR sample with metadata from that GstBuffer."""
from __future__ import annotations

import json
import signal
from struct import Struct
import sys


METADATA_SIZE = Struct("<I")
MAX_METADATA_BYTES = 4096


def main() -> None:
    # Import only inside the Jetson capture process.
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    plugin_path, output_fd, *elements = sys.argv[1:]
    Gst.init(None)
    Gst.Plugin.load_file(plugin_path)
    pipeline = Gst.parse_launchv(elements)
    source = pipeline.get_by_name("camera")
    converter = pipeline.get_by_name("converter")
    sink = pipeline.get_by_name("frames")
    source_pad = source.get_static_pad("src")
    converter_pad = converter.get_static_pad("src")
    bus = pipeline.get_bus()
    stopping = False

    def stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    try:
        pipeline.set_state(Gst.State.PLAYING)
        with open(int(output_fd), "wb") as output:
            while not stopping:
                error = bus.pop_filtered(Gst.MessageType.ERROR)
                if error:
                    detail, debug = error.parse_error()
                    raise RuntimeError(f"{detail}: {debug}")
                sample = sink.emit("try-pull-sample", Gst.SECOND // 10)
                if sample is None:
                    if bus.pop_filtered(Gst.MessageType.EOS):
                        break
                    continue
                buffer = sample.get_buffer()
                meta = buffer.get_custom_meta("RescueArgusCapture")
                if meta is None:
                    raise RuntimeError("BGR buffer is missing its Argus capture metadata")
                fields = meta.get_structure()
                names = (fields.nth_field_name(index) for index in range(fields.n_fields()))
                metadata = {name: fields.get_value(name) for name in names}
                caps = sample.get_caps()
                video = caps.get_structure(0)
                width, height = video.get_value("width"), video.get_value("height")
                expected_size = ((width * 3 + 3) // 4 * 4) * height
                if buffer.get_size() != expected_size:
                    raise RuntimeError(f"Unexpected packed BGR size {buffer.get_size()}, expected {expected_size}")
                metadata.update(
                    gst_pts_ns=None if buffer.pts == Gst.CLOCK_TIME_NONE else buffer.pts,
                    gst_nv12_caps=source_pad.get_current_caps().to_string(),
                    gst_bgrx_caps=converter_pad.get_current_caps().to_string(),
                    gst_bgr_caps=caps.to_string(),
                )
                encoded = json.dumps(metadata, allow_nan=False).encode("utf-8")
                if len(encoded) > MAX_METADATA_BYTES:
                    raise RuntimeError(f"Argus metadata is too large: {len(encoded)} bytes")
                output.write(METADATA_SIZE.pack(len(encoded)))
                output.write(encoded)
                output.write(buffer.extract_dup(0, buffer.get_size()))
                output.flush()
    finally:
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()

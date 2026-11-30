"""Module 1 Video Receivers: Primary GStreamer (PyGObject) + Fallback 1 Low-Delay PyAV.

Critical verified constraints for consumer DJI Tello (TLW004) on Raspberry Pi 5:
1. Official SDK UDP 11111 sends RAW H.264 Annex-B 1460-byte chunks (NO RTP header,
   NO 2-byte TelloPy header). Do NOT place an unfixed `video/x-h264,...` capsfilter
   between `udpsrc` and `h264parse` — GStreamer `gstcapsfilter` rejects unfixed
   framerate/dimensions with error (-5) on the first UDP packet.
2. Raspberry Pi 5 BCM2712 has NO H.264 hardware decoder -> software `avdec_h264`.
3. `avdec_h264 max-threads=1` avoids multi-thread frame-buffering latency (+1 frame/thread).
4. `appsink drop=true max-buffers=1 sync=false` enforces deterministic low latency.
5. Output caps `video/x-raw,format=RGB` without hardcoded width/height adapts dynamically
   to both 960x720 and 1280x720 Tello streams while skipping BGR->RGB copy.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Optional
import numpy as np

from tello_tracker.config import PreprocessConfig, TelloConfig
from tello_tracker.preprocess.preprocessor import LetterboxPreprocessor
from tello_tracker.receiver.latest_buffer import LatestFrameBuffer
from tello_tracker.receiver.tello_sdk import TelemetryRingBuffer
from tello_tracker.timing import LatencyStats, now_ns
from tello_tracker.types import FramePacket

logger = logging.getLogger(__name__)


def build_tello_gst_pipeline_str(
    cfg: TelloConfig,
    record_video_path: Optional[str | Path] = None,
) -> str:
    """Builds the Pi-5-verified low-latency GStreamer pipeline for Tello UDP 11111.

    When `record_video_path` is provided, inserts a zero-reencode `tee` right after
    `h264parse` (BEFORE `avdec_h264`) so raw H.264 is muxed directly into crash-safe
    Matroska (`.mkv`) via a `leaky=downstream` queue with 0 ms E2E impact on live tracking.
    """
    if record_video_path is None:
        return (
            f"udpsrc address=0.0.0.0 port={cfg.video_port} buffer-size={cfg.udp_rcvbuf_bytes} ! "
            "h264parse ! "
            f"avdec_h264 max-threads={cfg.avdec_max_threads} ! "
            f"videoconvert n-threads={cfg.videoconvert_threads} ! "
            "video/x-raw,format=RGB ! "
            "appsink name=sink drop=true max-buffers=1 sync=false emit-signals=true"
        )

    rec_str = str(Path(record_video_path)).replace("\\", "/").replace('"', '\\"')
    return (
        f"udpsrc address=0.0.0.0 port={cfg.video_port} buffer-size={cfg.udp_rcvbuf_bytes} "
        "do-timestamp=true ! "
        "h264parse ! "
        "tee name=t "
        "t. ! queue name=live_q max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
        f"avdec_h264 max-threads={cfg.avdec_max_threads} ! "
        f"videoconvert n-threads={cfg.videoconvert_threads} ! "
        "video/x-raw,format=RGB ! "
        "appsink name=sink drop=true max-buffers=1 sync=false emit-signals=true "
        "t. ! queue name=rec_q max-size-buffers=300 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
        "h264parse config-interval=1 ! "
        "matroskamux ! "
        f'filesink name=rec_sink location="{rec_str}" async=false sync=false'
    )


class GStreamerTelloReceiver:
    """Primary low-latency GStreamer receiver with optional receiver-thread pre-letterbox
    and zero-reencode Matroska (.mkv) flight blackbox recording."""

    def __init__(
        self,
        cfg: TelloConfig,
        latest_buf: LatestFrameBuffer,
        telemetry_buf: Optional[TelemetryRingBuffer] = None,
        stats: Optional[LatencyStats] = None,
        preprocess_cfg: Optional[PreprocessConfig] = None,
        record_video_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.latest_buf = latest_buf
        self.telemetry_buf = telemetry_buf
        self.stats = stats
        self.preprocess_cfg = preprocess_cfg
        self.record_video_path = Path(record_video_path) if record_video_path is not None else None
        self._letterboxer: Optional[LetterboxPreprocessor] = (
            LetterboxPreprocessor(preprocess_cfg, ring_size=4)
            if (preprocess_cfg is not None and preprocess_cfg.offload_to_receiver)
            else None
        )
        self._pipeline = None
        self._bus_stop = threading.Event()
        self._bus_thread: Optional[threading.Thread] = None
        self._frame_id = 0

    def start(self) -> None:
        import gi  # Imported lazily so Windows desktop tests do not require PyGObject

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        if self.record_video_path is not None:
            self.record_video_path.parent.mkdir(parents=True, exist_ok=True)
        pipe_str = build_tello_gst_pipeline_str(self.cfg, record_video_path=self.record_video_path)
        logger.info("Starting GStreamer Tello receiver: %s", pipe_str)
        self._pipeline = Gst.parse_launch(pipe_str)
        appsink = self._pipeline.get_by_name("sink")
        appsink.connect("new-sample", self._on_new_sample)

        self._bus_stop.clear()
        self._bus_thread = threading.Thread(
            target=self._watch_bus, name="gst-bus-watch", daemon=True
        )
        self._bus_thread.start()

        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            logger.error("GStreamer pipeline failed to transition to PLAYING!")

    def _watch_bus(self) -> None:
        from gi.repository import Gst

        if self._pipeline is None:
            return
        bus = self._pipeline.get_bus()
        while not self._bus_stop.is_set():
            msg = bus.timed_pop(250 * Gst.MSECOND)
            if msg is None:
                continue
            if msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                logger.error("GStreamer ERROR: %s | debug=%s", err, dbg)
            elif msg.type == Gst.MessageType.WARNING:
                err, dbg = msg.parse_warning()
                logger.warning("GStreamer WARNING: %s | debug=%s", err, dbg)
            elif msg.type == Gst.MessageType.EOS:
                logger.info("GStreamer received EOS on UDP stream.")

    def _on_new_sample(self, sink):
        from gi.repository import Gst

        t0 = now_ns()
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR
        rx_ns = now_ns()
        if self.stats is not None:
            self.stats.update_arrival(rx_ns)

        buf = sample.get_buffer()
        caps_struct = sample.get_caps().get_structure(0)
        w = int(caps_struct.get_value("width"))
        h = int(caps_struct.get_value("height"))

        ok, map_info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            # Copy compactly so appsink recycles GstBuffer immediately without stalling
            rgb = np.frombuffer(map_info.data, dtype=np.uint8).reshape((h, w, 3)).copy()
        finally:
            buf.unmap(map_info)

        # Optional receiver-thread pre-letterbox (4-slot lock-free ring buffer -> 0 ms on NPU loop!)
        lb_rgb = None
        lb_meta = None
        lb_ms = 0.0
        if self._letterboxer is not None:
            lb_rgb, lb_meta, lb_ms = self._letterboxer.letterbox_array(rgb)

        self._frame_id += 1
        if self._frame_id == 1:
            logger.info(
                "First Tello video frame decoded cleanly: %dx%d RGB (pre_letterbox=%s, rec=%s)",
                w,
                h,
                self._letterboxer is not None,
                str(self.record_video_path) if self.record_video_path is not None else "OFF",
            )
        snap = self.telemetry_buf.nearest_to(rx_ns) if self.telemetry_buf is not None else None
        pkt = FramePacket(
            frame_id=self._frame_id,
            rx_ns=rx_ns,
            rgb=rgb,
            width=w,
            height=h,
            decode_ms=(now_ns() - t0) / 1e6,
            telemetry=snap,
            letterbox_rgb=lb_rgb,
            letterbox_meta=lb_meta,
            letterbox_ms=lb_ms,
        )
        self.latest_buf.push(pkt)
        return Gst.FlowReturn.OK

    def stop(self) -> None:
        self._bus_stop.set()
        if self._bus_thread is not None and self._bus_thread.is_alive():
            self._bus_thread.join(timeout=1.0)
        if self._pipeline is not None:
            from gi.repository import Gst

            # Send clean EOS so matroskamux writes seek/duration Cues before closing raw.mkv
            if self.record_video_path is not None:
                try:
                    self._pipeline.send_event(Gst.Event.new_eos())
                    bus = self._pipeline.get_bus()
                    bus.timed_pop_filtered(
                        1500 * Gst.MSECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
                    )
                except Exception as exc:
                    logger.debug("GStreamer EOS flush note: %s", exc)
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None


class PyAVTelloReceiver:
    """Fallback 1 pure-Python venv receiver fixing DJITelloPy's PIL/buffering/stop bugs."""

    def __init__(
        self,
        cfg: TelloConfig,
        latest_buf: LatestFrameBuffer,
        telemetry_buf: Optional[TelemetryRingBuffer] = None,
        stats: Optional[LatencyStats] = None,
        preprocess_cfg: Optional[PreprocessConfig] = None,
        record_video_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg
        self.latest_buf = latest_buf
        self.telemetry_buf = telemetry_buf
        self.stats = stats
        self.preprocess_cfg = preprocess_cfg
        self.record_video_path = Path(record_video_path) if record_video_path is not None else None
        if self.record_video_path is not None:
            logger.warning(
                "Zero-reencode MKV tee recording requires video_backend='gstreamer'; "
                "PyAV fallback will skip raw MKV capture."
            )
        self._letterboxer: Optional[LetterboxPreprocessor] = (
            LetterboxPreprocessor(preprocess_cfg, ring_size=4)
            if (preprocess_cfg is not None and preprocess_cfg.offload_to_receiver)
            else None
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._container = None
        self._frame_id = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="tello-pyav-rx", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import av

        url = (
            f"udp://@0.0.0.0:{self.cfg.video_port}"
            f"?overrun_nonfatal=1&fifo_size={self.cfg.udp_rcvbuf_bytes}"
        )
        opts = {
            "fflags": "nobuffer",
            "flags": "low_delay",
            "analyzeduration": "500000",
            "probesize": "32768",
        }
        while not self._stop_event.is_set():
            try:
                self._container = av.open(url, options=opts, timeout=(5.0, 1.0))
                stream = self._container.streams.video[0]
                stream.thread_count = self.cfg.avdec_max_threads
                stream.thread_type = "SLICE"
                for frame in self._container.decode(video=0):
                    if self._stop_event.is_set():
                        break
                    t0 = now_ns()
                    rgb = frame.to_ndarray(format="rgb24")
                    rx_ns = now_ns()
                    if self.stats is not None:
                        self.stats.update_arrival(rx_ns)
                    self._frame_id += 1
                    h, w = rgb.shape[:2]
                    snap = (
                        self.telemetry_buf.nearest_to(rx_ns)
                        if self.telemetry_buf is not None
                        else None
                    )
                    lb_rgb = None
                    lb_meta = None
                    lb_ms = 0.0
                    if self._letterboxer is not None:
                        lb_rgb, lb_meta, lb_ms = self._letterboxer.letterbox_array(rgb)
                    self.latest_buf.push(
                        FramePacket(
                            frame_id=self._frame_id,
                            rx_ns=rx_ns,
                            rgb=rgb,
                            width=w,
                            height=h,
                            decode_ms=(now_ns() - t0) / 1e6,
                            telemetry=snap,
                            letterbox_rgb=lb_rgb,
                            letterbox_meta=lb_meta,
                            letterbox_ms=lb_ms,
                        )
                    )
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning("PyAV stream read interrupted (%s); retrying...", exc)
            finally:
                if self._container is not None:
                    try:
                        self._container.close()
                    except Exception:
                        pass
                    self._container = None

    def stop(self) -> None:
        self._stop_event.set()
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

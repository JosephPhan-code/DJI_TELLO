"""Comprehensive safety, control-law, Mouse UI, and dry-run isolation tests."""

from __future__ import annotations

from pathlib import Path
import socket
import time
import pytest

from tello_tracker.config import AppConfig, FlightControlConfig, TelloConfig
from tello_tracker.control.visual_servoing import (
    FlightMode,
    FlightStage,
    RCCommand,
    VisualServoingController,
    ZERO_RC,
)
from tello_tracker.receiver.flight_session import (
    SupervisedFlightSession,
    validate_supervised_command,
)
from tello_tracker.sim.flight_hud import (
    FlightHUDCallbacks,
    MOUSE_LBUTTON_DOWN,
    MOUSE_LBUTTON_UP,
    MOUSE_MOVE,
    MOUSE_RBUTTON_DOWN,
    MouseControlPanelLogic,
)
from tello_tracker.timing import now_ns
from tello_tracker.types import (
    SafetyDecision,
    SafetyMode,
    TargetState,
    TargetStatus,
    TelemetrySnapshot,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_decision(
    t_ns: int,
    ex: float = 0.0,
    ey: float = 0.0,
    box_w: float = 135.0,
    box_h: float = 100.0,
    status: TargetStatus = TargetStatus.LOCKED,
    mode: SafetyMode = SafetyMode.NOMINAL,
    frame_age_ms: float = 35.0,
    track_id: int | None = 1,
) -> SafetyDecision:
    cx = 480.0 + ex * 480.0
    cy = 360.0 + ey * 360.0
    bbox = (cx - box_w / 2.0, cy - box_h / 2.0, cx + box_w / 2.0, cy + box_h / 2.0)
    st = TargetState(
        frame_id=1,
        frame_rx_ns=t_ns,
        state_ready_ns=t_ns,
        status=status,
        track_id=track_id,
        bbox_raw_xyxy=bbox if status != TargetStatus.LOST else None,
        bbox_smooth_xyxy=bbox if status != TargetStatus.LOST else None,
        center_norm_xy=(ex, ey) if status != TargetStatus.LOST else None,
        velocity_px_s=(0.0, 0.0),
        confidence=0.9 if status == TargetStatus.LOCKED else 0.0,
        est_distance_m=1.5,
        distance_reliable=status == TargetStatus.LOCKED,
    )
    return SafetyDecision(
        mode=mode,
        allow_sim_control=(mode != SafetyMode.SAFE_HALT),
        reasons=(),
        frame_age_ms=frame_age_ms,
        validated_state=st,
    )


def _ok_tel(t_ns: int, height_cm: int = 120, bat: int = 85, temp: int = 58) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        rx_ns=t_ns,
        battery_pct=bat,
        temph_c=temp,
        height_cm=height_cm,
        tof_cm=height_cm,
    )


class _DummyUDPSocket:
    def __init__(self, replies: list[bytes] | None = None, stale: list[bytes] | None = None) -> None:
        self.sent: list[bytes] = []
        self.closed = False
        self._timeout: float = 1.0
        self._stale: list[bytes] = list(stale or [])
        self._replies: list[bytes] = list(replies) if replies is not None else [b"ok"] * 30

    def settimeout(self, t: float) -> None:
        self._timeout = float(t)

    def sendto(self, data: bytes, _addr) -> int:
        self.sent.append(data)
        return len(data)

    def recvfrom(self, _n: int) -> tuple[bytes, tuple[str, int]]:
        if self._stale:
            return self._stale.pop(0), ("192.168.10.1", 8889)
        if self._timeout == 0.0:
            raise BlockingIOError()
        if self._replies:
            return self._replies.pop(0), ("192.168.10.1", 8889)
        raise socket.timeout()

    def close(self) -> None:
        self.closed = True


# --- 1. Config & Dual-Lock Invariants ---


def test_default_config_keeps_flight_disabled_and_indoor_config_keeps_safe_airgap() -> None:
    default_cfg = AppConfig.from_yaml(ROOT / "configs" / "default_yolo26s_p2.yaml")
    assert default_cfg.tello.allow_flight_commands is False
    assert default_cfg.flight.enabled is False

    flight_cfg = AppConfig.from_yaml(ROOT / "configs" / "flight_follow_indoor.yaml")
    # Even in flight YAML, passive SafeTelloSession air-gap flag remains False!
    assert flight_cfg.tello.allow_flight_commands is False
    assert flight_cfg.flight.enabled is True
    assert flight_cfg.flight.default_stage == 1
    assert flight_cfg.flight.max_lr == 0


def test_supervised_command_firewall_blocks_blocking_motion_and_edu_cmds() -> None:
    for ok_cmd in ("command", "streamon", "streamoff", "battery?", "takeoff", "land", "emergency", "rc 0 -10 15 20"):
        validate_supervised_command(ok_cmd)

    for banned in (
        "forward 50",
        "back 30",
        "left 20",
        "right 20",
        "up 40",
        "down 40",
        "cw 90",
        "ccw 90",
        "go 20 20 20 20",
        "curve 1 2 3 4 5 6 10",
        "flip f",
        "ap mywifi pass",
        "motoron",
        "rc 150 0 0 0",  # out of range
        "rc 0 0 0",      # missing axis
    ):
        with pytest.raises(PermissionError):
            validate_supervised_command(banned)


# --- 2. Control Law: Signs, Deadzone, Slew-Rate, Stage Locks, Geofence, Proximity Brake ---


def test_stage_axis_locks_and_physical_signs() -> None:
    cfg = FlightControlConfig(slew_rate_per_tick=100)  # disable slew ramp to check steady signs
    t0 = now_ns()
    tel = _ok_tel(t0, height_cm=120)

    # Target is RIGHT (ex=+0.5), ABOVE center (ey=-0.5), and FAR (tiny 60x45 box -> d_norm=0.0625 < 0.14)
    dec = _make_decision(t0, ex=0.5, ey=-0.5, box_w=60.0, box_h=45.0)

    # Stage 1: ONLY yaw > 0; ud, fb, lr MUST be strictly 0
    ctrl1 = VisualServoingController(cfg, dry_run=True, initial_stage=1)
    ctrl1.step(dec, telemetry=tel, now_t_ns=t0)
    assert ctrl1.request_takeoff()[0]
    assert ctrl1.request_toggle_auto_follow()[0]
    s1 = ctrl1.step(dec, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s1.mode == FlightMode.AUTO_FOLLOW
    assert s1.rc.yaw > 0
    assert s1.rc.ud == 0
    assert s1.rc.fb == 0
    assert s1.rc.lr == 0

    # Stage 2: yaw > 0 AND ud > 0 (climb to match higher drone); fb & lr MUST remain 0
    ctrl2 = VisualServoingController(cfg, dry_run=True, initial_stage=2)
    ctrl2.step(dec, telemetry=tel, now_t_ns=t0)
    ctrl2.request_takeoff()
    ctrl2.request_toggle_auto_follow()
    s2 = ctrl2.step(dec, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s2.rc.yaw > 0
    assert s2.rc.ud > 0
    assert s2.rc.fb == 0
    assert s2.rc.lr == 0

    # Stage 3 with off-center target (|ex|=0.5 > 0.35): centering gate MUST block forward fb
    ctrl3 = VisualServoingController(cfg, dry_run=True, initial_stage=3)
    ctrl3.step(dec, telemetry=tel, now_t_ns=t0)
    ctrl3.request_takeoff()
    ctrl3.request_toggle_auto_follow()
    s3_off = ctrl3.step(dec, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s3_off.rc.fb == 0
    assert "fb_blocked_off_center" in s3_off.reasons

    # Stage 3 with centered far target (ex=0.1, ey=-0.1, d_norm=0.0625 < 0.14): fb > 0!
    dec_center_far = _make_decision(t0 + 100_000_000, ex=0.1, ey=-0.1, box_w=60.0, box_h=45.0)
    s3_on = ctrl3.step(dec_center_far, telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s3_on.rc.fb > 0
    assert s3_on.rc.lr == 0


def test_deadzone_slew_rate_and_instant_hover_brake() -> None:
    cfg = FlightControlConfig(slew_rate_per_tick=5, max_yaw=35)
    t0 = now_ns()
    tel = _ok_tel(t0)
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=1)

    # Inside deadzone -> strictly zero RC
    dec_dz = _make_decision(t0, ex=0.03, ey=-0.04)
    ctrl.step(dec_dz, telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    s_dz = ctrl.step(dec_dz, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s_dz.rc == ZERO_RC

    # Large right error -> slew rate caps first step at +5, second step at +10
    dec_big = _make_decision(t0 + 100_000_000, ex=0.9, ey=0.0)
    s_r1 = ctrl.step(dec_big, telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s_r1.rc.yaw == 5
    s_r2 = ctrl.step(dec_big, telemetry=tel, now_t_ns=t0 + 150_000_000)
    assert s_r2.rc.yaw == 10

    # Instant HOVER must bypass slew rate and immediately snap to (0, 0, 0, 0)
    ctrl.request_hover("test_hover")
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    assert ctrl.latest_snapshot.rc == ZERO_RC


def test_altitude_geofence_and_proximity_standoff_brake() -> None:
    cfg = FlightControlConfig(slew_rate_per_tick=100, h_min_cm=60, h_max_cm=200, d_target=0.14, d_brake=0.26)
    t0 = now_ns()
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)

    # Target ABOVE center while Tello already at ceiling (205 cm) -> ud clamped to 0
    dec_hi = _make_decision(t0, ex=0.0, ey=-0.6, box_w=135.0, box_h=100.0)
    tel_ceil = _ok_tel(t0, height_cm=205)
    ctrl.step(dec_hi, telemetry=tel_ceil, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    s_ceil = ctrl.step(dec_hi, telemetry=tel_ceil, now_t_ns=t0 + 50_000_000)
    assert s_ceil.rc.ud == 0
    assert s_ceil.geofence_clamped == "h_max"

    # Target BELOW center while Tello near floor (55 cm) -> ud clamped to 0
    dec_lo = _make_decision(t0 + 100_000_000, ex=0.0, ey=0.6, box_w=135.0, box_h=100.0)
    tel_floor = _ok_tel(t0 + 100_000_000, height_cm=55)
    s_floor = ctrl.step(dec_lo, telemetry=tel_floor, now_t_ns=t0 + 100_000_000)
    assert s_floor.rc.ud == 0
    assert s_floor.geofence_clamped == "h_min"

    # Target VERY CLOSE (400x300 box -> diag=500 / 1200 = 0.417 >= 0.26) -> immediate backward retreat!
    dec_close = _make_decision(t0 + 150_000_000, ex=0.0, ey=0.0, box_w=400.0, box_h=300.0)
    s_brk = ctrl.step(dec_close, telemetry=_ok_tel(t0 + 150_000_000, height_cm=120), now_t_ns=t0 + 150_000_000)
    assert s_brk.proximity_brake_active is True
    assert s_brk.rc.fb < 0
    assert abs(s_brk.rc.fb) <= cfg.max_brake_fb


def test_failsafe_halt_degraded_derating_and_autoland() -> None:
    cfg = FlightControlConfig(slew_rate_per_tick=100, link_autoland_s=4.0, critical_battery_pct=15)
    t0 = now_ns()
    tel = _ok_tel(t0)
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)

    dec_ok = _make_decision(t0, ex=0.2, ey=0.0, box_w=60.0, box_h=45.0)
    ctrl.step(dec_ok, telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()

    # COASTING -> DEGRADED: fb forced to 0, yaw kept derated
    dec_coast = _make_decision(t0 + 50_000_000, ex=0.2, ey=0.0, box_w=60.0, box_h=45.0, status=TargetStatus.COASTING, mode=SafetyMode.DEGRADED)
    s_c = ctrl.step(dec_coast, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s_c.mode == FlightMode.AUTO_FOLLOW
    assert s_c.rc.fb == 0

    # OCCLUDED -> FAILSAFE_HOVER immediately with rc(0, 0, 0, 0)
    dec_occ = _make_decision(t0 + 100_000_000, ex=0.2, ey=0.0, status=TargetStatus.OCCLUDED, mode=SafetyMode.DEGRADED)
    s_o = ctrl.step(dec_occ, telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s_o.mode == FlightMode.FAILSAFE_HOVER
    assert s_o.rc == ZERO_RC

    # Critical low battery (14% <= 15%) triggers auto-land!
    tel_low = _ok_tel(t0 + 200_000_000, bat=14)
    s_bat = ctrl.step(dec_ok, telemetry=tel_low, now_t_ns=t0 + 200_000_000)
    assert s_bat.auto_land_requested is True
    assert s_bat.mode == FlightMode.LANDING
    assert s_bat.rc == ZERO_RC


def test_one_click_set_dist_calibration_and_stage_upgrade_safety() -> None:
    cfg = FlightControlConfig()
    t0 = now_ns()
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=1)
    # 192x144 box -> diag=240 / 1200 = 0.200
    dec = _make_decision(t0, ex=0.0, ey=0.0, box_w=192.0, box_h=144.0)
    ctrl.step(dec, telemetry=_ok_tel(t0), now_t_ns=t0)
    ok, _ = ctrl.calibrate_target_distance()
    assert ok is True
    assert ctrl.d_target == pytest.approx(0.200, abs=1e-3)
    assert ctrl.d_brake >= ctrl.d_target + 0.08

    # User-selected closer distance (d=0.50) must also be accepted freely without d>0.38 block
    dec_close = _make_decision(t0 + 50_000_000, ex=0.0, ey=0.0, box_w=480.0, box_h=360.0)
    ctrl.step(dec_close, telemetry=_ok_tel(t0 + 50_000_000), now_t_ns=t0 + 50_000_000)
    ok2, _ = ctrl.calibrate_target_distance()
    assert ok2 is True
    assert ctrl.d_target == pytest.approx(0.500, abs=1e-3)
    assert ctrl.d_brake >= ctrl.d_target + 0.10

    # Upgrading stage S1 -> S3 while in AUTO_FOLLOW safely drops back to MANUAL_HOVER
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    assert ctrl.mode == FlightMode.AUTO_FOLLOW
    ctrl.set_stage(3)
    assert ctrl.stage == FlightStage.FOLLOW_3DOF
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    assert ctrl.latest_snapshot.rc == ZERO_RC


# --- 3. Mouse Control Panel UI: Clicks, Right-Click HOVER, Deadman Pad, 2x E-STOP ---


def test_mouse_panel_right_click_hover_deadman_pad_and_2x_estop() -> None:
    cfg = FlightControlConfig()
    t0 = now_ns()
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=1)
    dec = _make_decision(t0, ex=0.2, ey=0.0)
    ctrl.step(dec, telemetry=_ok_tel(t0), now_t_ns=t0)

    fake_clock = [100.0]
    estop_called = [0]

    def _estop(reason: str):
        estop_called[0] += 1
        return ctrl.request_emergency(reason)

    panel = MouseControlPanelLogic(
        callbacks=FlightHUDCallbacks(
            on_takeoff=ctrl.request_takeoff,
            on_toggle_auto=ctrl.request_toggle_auto_follow,
            on_hover=ctrl.request_hover,
            on_land=ctrl.request_land,
            on_emergency=_estop,
            on_set_stage=ctrl.set_stage,
            on_set_dist=ctrl.calibrate_target_distance,
            on_manual_nudge=ctrl.set_manual_nudge,
        ),
        manual_rc_speed=22,
        manual_yaw_speed=30,
        clock=lambda: fake_clock[0],
    )

    def _center(btn_id: str) -> tuple[int, int]:
        b = next(x for x in panel.buttons if x.btn_id == btn_id)
        return (b.x1 + b.x2) // 2, (b.y1 + b.y2) // 2

    # 1. Click [TAKEOFF] -> MANUAL_HOVER, then click [AUTO FOLLOW] -> AUTO_FOLLOW
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, *_center("takeoff")) == "takeoff"
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, *_center("auto_follow")) == "auto_follow"
    assert ctrl.mode == FlightMode.AUTO_FOLLOW

    # 2. Right-Click ANYWHERE on video area (100, 100) -> INSTANT HOVER!
    assert panel.handle_mouse_event(MOUSE_RBUTTON_DOWN, 100, 100) == "hover"
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    assert ctrl.latest_snapshot.rc == ZERO_RC

    # 3. Deadman Manual Pad: press [UP] -> ud=+22 (preempts AUTO); move cursor outside -> immediate 0!
    panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, *_center("auto_follow"))
    assert ctrl.mode == FlightMode.AUTO_FOLLOW
    ux, uy = _center("pad_up")
    panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, ux, uy)
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    assert ctrl.latest_snapshot.rc == RCCommand(0, 0, 22, 0)

    # Dragging cursor off button immediately stops movement (deadman safety!)
    panel.handle_mouse_event(MOUSE_MOVE, 50, 50)
    assert ctrl.latest_snapshot.rc == ZERO_RC

    # Hold [CW] then release LBUTTON_UP anywhere -> immediate 0
    panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, *_center("pad_cw"))
    assert ctrl.latest_snapshot.rc == RCCommand(0, 0, 0, 30)
    panel.handle_mouse_event(MOUSE_LBUTTON_UP, *_center("pad_cw"))
    assert ctrl.latest_snapshot.rc == ZERO_RC

    # 4. E-STOP requires 2 clicks within 2.0s (1st click arms only; expired click does NOT fire)
    ex, ey = _center("estop")
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, ex, ey) == "estop_armed"
    assert estop_called[0] == 0
    fake_clock[0] += 2.5  # expired window
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, ex, ey) == "estop_armed"
    assert estop_called[0] == 0
    fake_clock[0] += 0.5  # 2nd click inside 2.0s window -> FIRES!
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, ex, ey) == "estop_fired"
    assert estop_called[0] == 1
    assert ctrl.mode == FlightMode.EMERGENCY


# --- 4. SupervisedFlightSession Dry-Run Isolation & Armed UDP Verification ---


def test_dry_run_session_transmits_zero_flight_commands_over_udp() -> None:
    dummy_sock = _DummyUDPSocket()
    flight_cfg = FlightControlConfig(enabled=True, rc_hz=20.0)
    ctrl = VisualServoingController(flight_cfg, dry_run=True, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=flight_cfg,
        controller=ctrl,
        arm_flight=False,
        sock_factory=lambda: dummy_sock,
    )
    r1, r2 = session.start_stream()
    assert (r1, r2) == ("ok", "ok")
    assert session.dry_run is True

    # Trigger virtual takeoff, manual nudge, land, emergency
    session.trigger_takeoff_async()
    ctrl.set_manual_nudge(yaw=20)
    time.sleep(0.12)
    session.trigger_land_async()
    session.trigger_emergency()
    session.stop()

    sent_strs = [b.decode("ascii") for b in dummy_sock.sent]
    # Passive video init commands ARE allowed
    assert "command" in sent_strs
    assert "streamon" in sent_strs
    # ZERO physical flight commands may ever hit the UDP socket in dry-run!
    for s in sent_strs:
        assert not s.startswith("rc "), f"Dry-run leaked RC command: {s}"
        assert s not in ("takeoff", "land", "emergency"), f"Dry-run leaked flight command: {s}"
    assert session.rc_tx_count == 0
    assert session.dry_run_rc_count >= 1


def test_armed_session_requires_flight_enabled_and_sends_rc_and_shutdown_land() -> None:
    # Attempting to arm when flight.enabled=False must raise PermissionError
    disabled_cfg = FlightControlConfig(enabled=False)
    ctrl_dis = VisualServoingController(disabled_cfg, dry_run=False)
    with pytest.raises(PermissionError):
        SupervisedFlightSession(TelloConfig(), disabled_cfg, ctrl_dis, arm_flight=True)

    # Armed session with dummy socket transmits takeoff, 15Hz RC, and auto-lands on stop()
    dummy_sock = _DummyUDPSocket()
    enabled_cfg = FlightControlConfig(enabled=True, rc_hz=20.0)
    ctrl = VisualServoingController(enabled_cfg, dry_run=False, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=enabled_cfg,
        controller=ctrl,
        arm_flight=True,
        sock_factory=lambda: dummy_sock,
    )
    session.MIN_CMD_GAP_S = 0.01  # speed up test pacing
    session.start_stream()
    session.trigger_takeoff_async()
    time.sleep(0.18)
    ctrl.set_manual_nudge(yaw=15)
    time.sleep(0.15)
    # Stopping while airborne MUST brake rc 0 0 0 0 and send 'land' automatically!
    session.stop()

    sent_strs = [b.decode("ascii") for b in dummy_sock.sent]
    assert "takeoff" in sent_strs
    assert any(s == "rc 0 0 0 15" for s in sent_strs), f"Expected RC yaw=15 in {sent_strs}"
    assert "rc 0 0 0 0" in sent_strs
    assert "land" in sent_strs
    assert session.rc_tx_count >= 1


def test_flight_hud_canvas_rendering_headless_smoke() -> None:
    import numpy as np
    from tello_tracker.sim.flight_hud import CANVAS_H, CANVAS_W, FlightControlHUD
    from tello_tracker.tracker.cmc import IDENTITY_2X3
    from tello_tracker.types import CMCResult, Track, TrackList

    cfg = FlightControlConfig()
    t0 = now_ns()
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)
    dec = _make_decision(t0, ex=0.25, ey=-0.15, box_w=380.0, box_h=280.0)
    tel = _ok_tel(t0, height_cm=120)
    snap = ctrl.step(dec, telemetry=tel, now_t_ns=t0)

    hud = FlightControlHUD(
        callbacks=FlightHUDCallbacks(
            on_takeoff=ctrl.request_takeoff,
            on_toggle_auto=ctrl.request_toggle_auto_follow,
            on_hover=ctrl.request_hover,
            on_land=ctrl.request_land,
            on_emergency=ctrl.request_emergency,
            on_set_stage=ctrl.set_stage,
            on_set_dist=ctrl.calibrate_target_distance,
            on_manual_nudge=ctrl.set_manual_nudge,
        ),
        snapshot_provider=lambda: ctrl.latest_snapshot,
        headless=True,
    )
    rgb = np.full((720, 960, 3), 64, dtype=np.uint8)
    tl = TrackList(
        frame_id=1,
        rx_ns=t0,
        tracks=(Track(1, 300, 200, 680, 480, 0.0, 0.0, 0.92, 0, 5, 5, 0),),
        cmc=CMCResult(matrix=IDENTITY_2X3, applied=False, reason="disabled"),
        track_ms=0.5,
        dt_frames=1.0,
    )
    hud._draw_waiting_pane("Waiting...", "Stage 0", snap)
    hud._draw_video_pane(rgb, tl, dec, snap, fps=27.0, e2e_ms=48.0, telemetry=tel, pi_health=(56.4, 0))
    hud._draw_mouse_panel(snap)
    assert hud._canvas.shape == (CANVAS_H, CANVAS_W, 3)
    assert hud._canvas.dtype == np.uint8
    # Also exercise thermal/low-battery alert state on health card
    tel_warn = TelemetrySnapshot(rx_ns=t0, battery_pct=18, temph_c=79, templ_c=75, height_cm=120, tof_cm=120)
    hud._draw_video_pane(rgb, tl, dec, snap, fps=27.0, e2e_ms=48.0, telemetry=tel_warn, pi_health=(76.2, 0x50000))
    hud.close()


def test_brief_loss_auto_resume_stiction_floor_and_hw_latch() -> None:
    cfg = FlightControlConfig(
        slew_rate_per_tick=100,
        min_effective_yaw=10,
        auto_resume_max_lost_s=3.0,
        auto_resume_confirm_frames=3,
    )
    t0 = now_ns()
    tel = _ok_tel(t0)
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=1)

    # Small error just outside deadzone (ex=0.08 -> Kp*0.08=4.4 -> boosted to stiction floor +10)
    dec_small = _make_decision(t0, ex=0.08, ey=0.0)
    ctrl.step(dec_small, telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    s1 = ctrl.step(dec_small, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s1.rc.yaw == 10

    # Brief occlusion -> immediate FAILSAFE_HOVER with ZERO_RC
    dec_occ = _make_decision(t0 + 100_000_000, status=TargetStatus.OCCLUDED, mode=SafetyMode.DEGRADED)
    s_occ = ctrl.step(dec_occ, telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s_occ.mode == FlightMode.FAILSAFE_HOVER
    assert s_occ.rc == ZERO_RC

    # Re-lock within 3.0s: 2 frames stay hovering, 3rd consecutive LOCKED frame resumes AUTO_FOLLOW!
    for k in (1, 2):
        s_wait = ctrl.step(
            _make_decision(t0 + (200 + k * 50) * 1_000_000, ex=0.3),
            telemetry=_ok_tel(t0 + (200 + k * 50) * 1_000_000),
            now_t_ns=t0 + (200 + k * 50) * 1_000_000,
        )
        assert s_wait.mode == FlightMode.FAILSAFE_HOVER
        assert s_wait.rc == ZERO_RC

    s_res = ctrl.step(
        _make_decision(t0 + 400_000_000, ex=0.3),
        telemetry=_ok_tel(t0 + 400_000_000),
        now_t_ns=t0 + 400_000_000,
    )
    assert s_res.mode == FlightMode.AUTO_FOLLOW
    assert s_res.rc.yaw >= 10

    # Hardware fault (low battery 18% <= 20%) MUST latch permanently and NOT auto-resume!
    tel_warn = _ok_tel(t0 + 500_000_000, bat=18)
    s_hw = ctrl.step(
        _make_decision(t0 + 500_000_000, ex=0.3), telemetry=tel_warn, now_t_ns=t0 + 500_000_000
    )
    assert s_hw.mode == FlightMode.FAILSAFE_HOVER
    assert s_hw.rc == ZERO_RC
    for k in range(5):
        ts = t0 + (600 + k * 50) * 1_000_000
        s_chk = ctrl.step(_make_decision(ts, ex=0.3), telemetry=_ok_tel(ts, bat=80), now_t_ns=ts)
        assert s_chk.mode == FlightMode.FAILSAFE_HOVER
        assert s_chk.rc == ZERO_RC


def test_land_always_transmits_even_if_fsm_disarmed_and_stale_udp_drained() -> None:
    # Regression for session_20261128_014008:
    # 1) Stale late replies ('66') must be drained before reading new command reply
    # 2) Clicking [LAND] MUST ALWAYS transmit 'land' even if FSM says DISARMED_GROUND!
    dummy_sock = _DummyUDPSocket(replies=[b"ok", b"ok", b"ok", b"ok"], stale=[b"66", b"ok"])
    cfg = FlightControlConfig(enabled=True, rc_hz=20.0)
    ctrl = VisualServoingController(cfg, dry_run=False, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=cfg,
        controller=ctrl,
        arm_flight=True,
        sock_factory=lambda: dummy_sock,
    )
    session.MIN_CMD_GAP_S = 0.01
    r1, r2 = session.start_stream()
    assert (r1, r2) == ("ok", "ok")
    assert ctrl.mode == FlightMode.DISARMED_GROUND

    ok, _ = session.trigger_land_async("mouse_land_button")
    assert ok is True
    time.sleep(0.20)
    session.stop()

    sent_strs = [b.decode("ascii") for b in dummy_sock.sent]
    assert "land" in sent_strs, f"Expected unconditional 'land' TX even from DISARMED_GROUND, got {sent_strs}"


def test_takeoff_timeout_stays_airborne_when_telemetry_confirms_hover() -> None:
    from tello_tracker.receiver.tello_sdk import TelemetryRingBuffer

    # Test 1: Resync when telemetry already shows Tello hovering upright
    dummy_sock = _DummyUDPSocket(replies=[b"ok", b"ok", b"ok", b"ok"])
    tel_buf = TelemetryRingBuffer()
    tel_buf.push(_ok_tel(now_ns(), height_cm=70))

    cfg = FlightControlConfig(enabled=True, rc_hz=20.0)
    ctrl = VisualServoingController(cfg, dry_run=False, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=cfg,
        controller=ctrl,
        telemetry_buf=tel_buf,
        arm_flight=True,
        sock_factory=lambda: dummy_sock,
    )
    session.MIN_CMD_GAP_S = 0.01
    session.start_stream()
    session.trigger_takeoff_async()
    time.sleep(0.15)
    assert ctrl.mode == FlightMode.MANUAL_HOVER
    session.stop()

    # Test 2: Takeoff starts on ground (h=0), reply times out, BUT telemetry now shows h=65cm -> MUST stay MANUAL_HOVER!
    tel_buf2 = TelemetryRingBuffer()
    tel_buf2.push(_ok_tel(now_ns(), height_cm=0))
    dummy_sock2 = _DummyUDPSocket(replies=[b"ok", b"ok", b"ok", b"ok"])
    ctrl2 = VisualServoingController(cfg, dry_run=False, initial_stage=1)
    session2 = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=cfg,
        controller=ctrl2,
        telemetry_buf=tel_buf2,
        arm_flight=True,
        sock_factory=lambda: dummy_sock2,
    )
    session2.MIN_CMD_GAP_S = 0.01
    session2.start_stream()
    orig_send = session2.send_command

    def _timeout_takeoff(cmd: str, timeout_s: float = 3.0) -> str:
        if cmd == "takeoff":
            tel_buf2.push(_ok_tel(now_ns(), height_cm=65))
            return "timeout"
        return orig_send(cmd, timeout_s=min(timeout_s, 0.2))

    session2.send_command = _timeout_takeoff  # type: ignore[method-assign]
    session2.trigger_takeoff_async()
    time.sleep(0.15)
    assert ctrl2.mode == FlightMode.MANUAL_HOVER
    session2.stop()


# --- 5. Packet 1-3 Tracking & Control-Law Upgrades (v2) ---


def test_zombie_primary_track_handover_switches_immediately_to_live_track() -> None:
    from tello_tracker.config import EstimationConfig
    from tello_tracker.estimation.state_estimator import TargetStateEstimator
    from tello_tracker.tracker.cmc import IDENTITY_2X3
    from tello_tracker.types import CMCResult, Track, TrackList

    est = TargetStateEstimator(
        EstimationConfig(zombie_handover_miss_frames=2, zombie_handover_min_conf=0.35),
        frame_w=960,
        frame_h=720,
    )
    cmc_off = CMCResult(matrix=IDENTITY_2X3.copy(), applied=False, reason="off")
    t0 = now_ns()

    # Frame 1: Lock onto track 1
    trk1_live = Track(1, 400, 300, 560, 400, 0.0, 0.0, 0.72, 0, age=5, hits=5, time_since_update=0)
    st1 = est.update(TrackList(1, t0, (trk1_live,), cmc_off, 0.2, 1.0))
    assert st1.track_id == 1 and st1.status == TargetStatus.LOCKED

    # Frame 2: Track 1 misses 1 frame inside frame -> stay loyal (no premature switch)
    trk1_m1 = Track(1, 400, 300, 560, 400, 0.0, 0.0, 0.72, 0, age=6, hits=5, time_since_update=1)
    trk2_live = Track(2, 420, 310, 580, 410, 0.0, 0.0, 0.65, 0, age=2, hits=2, time_since_update=0)
    st2 = est.update(TrackList(2, t0 + 33_000_000, (trk1_m1, trk2_live), cmc_off, 0.2, 1.0))
    assert st2.track_id == 1 and st2.status == TargetStatus.COASTING

    # Frame 3: Track 1 misses 2 frames -> zombie handover switches IMMEDIATELY to live track 2!
    trk1_m2 = Track(1, 400, 300, 560, 400, 0.0, 0.0, 0.72, 0, age=7, hits=5, time_since_update=2)
    st3 = est.update(TrackList(3, t0 + 66_000_000, (trk1_m2, trk2_live), cmc_off, 0.2, 1.0))
    assert st3.track_id == 2
    assert st3.status == TargetStatus.LOCKED
    assert st3.missed_frames == 0


def test_tracker_rejects_giant_low_conf_background_fp_and_scale_jump() -> None:
    from tello_tracker.config import CMCConfig, TrackerConfig
    from tello_tracker.tracker.trackers import OCSORT
    from tello_tracker.types import Detection, DetectionBatch

    tcfg = TrackerConfig(
        track_high_thresh=0.35,
        track_low_thresh=0.16,
        new_track_thresh=0.40,
        low_det_sanity_conf=0.28,
        low_det_max_area_ratio=0.45,
        low_det_max_scale_ratio=2.2,
    )
    trk = OCSORT(tcfg, CMCConfig(enabled=False))
    t0 = now_ns()

    # Frame 1: Establish clean 160x100 drone track near center
    b1 = DetectionBatch(1, t0, (Detection(400.0, 310.0, 560.0, 410.0, 0.72, 0),), 10.0, 0.5)
    tl1 = trk.update(b1, None, 960, 720)
    assert len(tl1.tracks) == 1 and tl1.tracks[0].time_since_update == 0

    # Frame 2: Only a giant low-conf (0.18) background FP covering >55% of frame overlaps track
    giant_fp = Detection(0.0, 180.0, 926.0, 710.0, 0.18, 0)
    b2 = DetectionBatch(2, t0 + 33_000_000, (giant_fp,), 10.0, 0.5)
    tl2 = trk.update(b2, None, 960, 720)
    assert len(tl2.tracks) == 1
    # Track MUST coast (NOT hijack onto the giant 926x530 false positive!)
    assert tl2.tracks[0].time_since_update == 1
    assert tl2.tracks[0].width < 250.0


def test_tracker_imu_yaw_shift_compensates_fast_camera_turn() -> None:
    from tello_tracker.config import CMCConfig, TrackerConfig
    from tello_tracker.tracker.trackers import OCSORT
    from tello_tracker.types import Detection, DetectionBatch

    tcfg = TrackerConfig(
        track_high_thresh=0.35,
        new_track_thresh=0.40,
        use_imu_yaw_compensation=True,
        camera_hfov_deg=69.0,
    )
    trk = OCSORT(tcfg, CMCConfig(enabled=False))
    t0 = now_ns()

    # Frame 1: Drone at x=[680..760] (80x60 tiny box) when Tello yaw=0 deg
    b1 = DetectionBatch(1, t0, (Detection(680.0, 330.0, 760.0, 390.0, 0.78, 0),), 10.0, 0.5)
    tl1 = trk.update(b1, None, 960, 720, ego_yaw_deg=0.0)
    tid = tl1.tracks[0].track_id

    # Frame 2: Tello rotates +16 deg CW -> target shifts left by ~960*(16/69) = -222.6 px -> [457..537]
    # Without IMU yaw shift, B-IoU would be 0.0 and spawn a new ID!
    b2 = DetectionBatch(2, t0 + 33_000_000, (Detection(457.0, 330.0, 537.0, 390.0, 0.76, 0),), 10.0, 0.5)
    tl2 = trk.update(b2, None, 960, 720, ego_yaw_deg=16.0)
    matched = [t for t in tl2.tracks if t.time_since_update == 0]
    assert len(matched) == 1
    assert matched[0].track_id == tid


def test_continuous_deadband_schmitt_hysteresis_and_edge_boost() -> None:
    cfg = FlightControlConfig(
        use_continuous_deadband=True,
        slew_rate_per_tick=100,
        deadzone_x=0.07,
        deadzone_y=0.08,
        hysteresis_exit_ratio=0.70,
        deadband_offset_yaw=14,
        deadband_offset_ud=15,
        kp_yaw=85.0,
        kd_yaw=0.0,
        kp_alt=85.0,
        kd_alt=0.0,
        edge_boost_yaw=0.70,
        edge_boost_alt=0.80,
        max_yaw=85,
        max_ud=70,
        lead_time_s=0.0,
    )
    t0 = now_ns()
    tel = _ok_tel(t0, height_cm=120)
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=2)
    ctrl.step(_make_decision(t0, ex=0.0, ey=0.0), telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()

    # 1. Error at 0.06 (< enter 0.07) stays strictly quiet (0)
    s0 = ctrl.step(_make_decision(t0 + 50_000_000, ex=0.06, ey=0.0), telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s0.rc.yaw == 0

    # 2. Cross enter threshold (0.08) -> starts smoothly near deadband_offset (14..18), NOT a 20 jump
    s1 = ctrl.step(_make_decision(t0 + 100_000_000, ex=0.08, ey=0.0), telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert 14 <= s1.rc.yaw <= 19

    # 3. Hysteresis: while receding to 0.055 (> exit 0.049, < enter 0.07), stays smoothly active
    s2 = ctrl.step(_make_decision(t0 + 150_000_000, ex=0.055, ey=0.0), telemetry=tel, now_t_ns=t0 + 150_000_000)
    assert s2.rc.yaw > 0

    # 4. Drops below exit 0.049 (0.040) -> turns cleanly OFF
    s3 = ctrl.step(_make_decision(t0 + 200_000_000, ex=0.040, ey=0.0), telemetry=tel, now_t_ns=t0 + 200_000_000)
    assert s3.rc.yaw == 0

    # 5. Monotonic responsiveness on vertical axis: ey=-0.20 (no longer trapped at flat 18!) & edge boost at -0.55
    s_mid = ctrl.step(_make_decision(t0 + 250_000_000, ex=0.0, ey=-0.20), telemetry=tel, now_t_ns=t0 + 250_000_000)
    s_edge = ctrl.step(_make_decision(t0 + 300_000_000, ex=0.0, ey=-0.55), telemetry=tel, now_t_ns=t0 + 300_000_000)
    assert s_mid.rc.ud >= 25
    assert s_edge.rc.ud >= 65


def test_bounded_predictive_lead_and_soft_centering_taper() -> None:
    cfg = FlightControlConfig(
        use_continuous_deadband=True,
        slew_rate_per_tick=100,
        kp_yaw=85.0,
        kd_yaw=0.0,
        deadband_offset_yaw=14,
        lead_time_s=0.15,
        max_lead_norm=0.15,
        lead_min_locked_frames=2,
        fb_center_gate_x=0.50,
        fb_center_gate_y=0.50,
        fb_center_taper_ratio=0.50,  # 100% inside 0.25, tapers to 0% at 0.50
        d_target=0.25,
        d_brake=0.40,
        max_fb=38,
    )
    t0 = now_ns()
    tel = _ok_tel(t0)

    def _dec_vel(ts: int, ex: float, vx_px_s: float, box_w: float = 100.0, box_h: float = 75.0):
        d = _make_decision(ts, ex=ex, ey=0.0, box_w=box_w, box_h=box_h)
        st = TargetState(**{**d.validated_state.__dict__, "velocity_px_s": (vx_px_s, 0.0)})
        return SafetyDecision(d.mode, d.allow_sim_control, d.reasons, d.frame_age_ms, st)

    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)
    ctrl.step(_dec_vel(t0, 0.15, 0.0), telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()

    # Build locked streak with zero velocity
    s_still = ctrl.step(_dec_vel(t0 + 50_000_000, 0.15, 0.0), telemetry=tel, now_t_ns=t0 + 50_000_000)
    # Same position ex=0.15, but moving fast right (+480 px/s => vx_norm=+1.0 => lead=+0.15)
    s_moving = ctrl.step(_dec_vel(t0 + 100_000_000, 0.15, 480.0), telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s_moving.rc.yaw > s_still.rc.yaw + 8

    # Soft centering taper: at ex=0.10 (<0.25) fb is full; at ex=0.38 (between 0.25 and 0.50) fb is tapered >0; at ex=0.52 fb==0
    s_fb_full = ctrl.step(_dec_vel(t0 + 150_000_000, 0.10, 0.0), telemetry=tel, now_t_ns=t0 + 150_000_000)
    s_fb_mid = ctrl.step(_dec_vel(t0 + 200_000_000, 0.38, 0.0), telemetry=tel, now_t_ns=t0 + 200_000_000)
    s_fb_blk = ctrl.step(_dec_vel(t0 + 250_000_000, 0.52, 0.0), telemetry=tel, now_t_ns=t0 + 250_000_000)
    assert s_fb_full.rc.fb > s_fb_mid.rc.fb > 0
    assert s_fb_blk.rc.fb == 0 and "fb_blocked_off_center" in s_fb_blk.reasons


def test_short_coast_keeps_yaw_ud_authority_while_locking_forward_fb() -> None:
    cfg = FlightControlConfig(
        use_continuous_deadband=True,
        slew_rate_per_tick=100,
        short_coast_frames=2,
        d_target=0.25,
        d_brake=0.40,
    )
    t0 = now_ns()
    tel = _ok_tel(t0)
    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)
    dec_ok = _make_decision(t0, ex=0.20, ey=-0.20, box_w=80.0, box_h=60.0)
    ctrl.step(dec_ok, telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    s_lock = ctrl.step(dec_ok, telemetry=tel, now_t_ns=t0 + 50_000_000)
    assert s_lock.rc.yaw > 20 and s_lock.rc.ud > 20 and s_lock.rc.fb > 0

    # Pure 1-frame coasting blur miss -> keeps full yaw/ud, strictly zeroes forward fb
    d_c1 = _make_decision(
        t0 + 100_000_000, ex=0.20, ey=-0.20, box_w=80.0, box_h=60.0,
        status=TargetStatus.COASTING, mode=SafetyMode.DEGRADED,
    )
    st_c1 = TargetState(**{**d_c1.validated_state.__dict__, "missed_frames": 1})
    dec_c1 = SafetyDecision(SafetyMode.DEGRADED, True, ("target_coasting",), 35.0, st_c1)
    s_c1 = ctrl.step(dec_c1, telemetry=tel, now_t_ns=t0 + 100_000_000)
    assert s_c1.rc.fb == 0
    assert s_c1.rc.yaw == s_lock.rc.yaw
    assert s_c1.rc.ud == s_lock.rc.ud

    # 3-frame coasting (> short_coast_frames=2) -> drops to 50% degraded derating
    st_c3 = TargetState(**{**d_c1.validated_state.__dict__, "missed_frames": 3})
    dec_c3 = SafetyDecision(SafetyMode.DEGRADED, True, ("target_coasting",), 35.0, st_c3)
    s_c3 = ctrl.step(dec_c3, telemetry=tel, now_t_ns=t0 + 150_000_000)
    assert s_c3.rc.fb == 0
    assert s_c3.rc.yaw < s_c1.rc.yaw


def test_event_driven_rc_wakeup_transmits_immediately_on_notify() -> None:
    dummy_sock = _DummyUDPSocket()
    # Set slow periodic rc_hz=5 Hz (200 ms period) to prove wakeup fires far faster than period!
    cfg = FlightControlConfig(enabled=True, rc_hz=5.0, rc_event_driven_min_gap_s=0.030)
    ctrl = VisualServoingController(cfg, dry_run=False, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=cfg,
        controller=ctrl,
        arm_flight=True,
        sock_factory=lambda: dummy_sock,
    )
    session.MIN_CMD_GAP_S = 0.01
    session.start_stream()
    ctrl.request_takeoff()
    time.sleep(0.05)  # initial RC sent
    before = session.rc_tx_count
    ctrl.set_manual_nudge(yaw=30, source="test")
    session.notify_rc_updated()
    time.sleep(0.06)  # much shorter than 200 ms periodic interval!
    assert session.rc_tx_count > before
    assert any(b"rc 0 0 0 30" == pkt for pkt in dummy_sock.sent)
    session.stop()


def test_rc_loop_rate_limits_zero_hover_but_keeps_instant_brake_edge() -> None:
    dummy_sock = _DummyUDPSocket()
    # min_gap_s=0.050 (max 20 Hz): spamming notify_rc_updated() during zero hover MUST stay <= 20 Hz,
    # whereas transitioning non-zero -> zero brakes immediately without waiting for min_gap_s!
    cfg = FlightControlConfig(enabled=True, rc_hz=15.0, rc_event_driven_min_gap_s=0.050)
    ctrl = VisualServoingController(cfg, dry_run=False, initial_stage=1)
    session = SupervisedFlightSession(
        tello_cfg=TelloConfig(),
        flight_cfg=cfg,
        controller=ctrl,
        arm_flight=True,
        sock_factory=lambda: dummy_sock,
    )
    session.MIN_CMD_GAP_S = 0.005
    session.start_stream()
    ctrl.request_takeoff()
    time.sleep(0.06)

    before = len([p for p in dummy_sock.sent if p.startswith(b"rc ")])
    for _ in range(15):
        session.notify_rc_updated()
        time.sleep(0.010)
    hover_sent = len([p for p in dummy_sock.sent if p.startswith(b"rc ")]) - before
    assert hover_sent <= 6, f"Zero-hover spammed {hover_sent} RC packets in 150ms!"

    ctrl.set_manual_nudge(yaw=20, source="test")
    session.notify_rc_updated()
    time.sleep(0.07)
    ctrl.set_manual_nudge(yaw=0, source="test_release")
    session.notify_rc_updated()
    time.sleep(0.03)
    session.stop()

    rc_pkts = [p for p in dummy_sock.sent if p.startswith(b"rc ")]
    assert any(p == b"rc 0 0 0 20" for p in rc_pkts)
    assert rc_pkts[-1] == b"rc 0 0 0 0"


# --- 6. v2.2 Full-Feature Verification (ISS-001..ISS-004) ---


def test_anti_reversal_clamp_blocks_wrong_sign_kick_on_approach() -> None:
    """ISS-001: Strong approaching velocity/D-term must clamp at 0, NEVER kick opposite sign."""
    cfg = FlightControlConfig(
        use_continuous_deadband=True,
        anti_reversal_clamp=True,
        slew_rate_per_tick=100,
        deadzone_x=0.07,
        hysteresis_exit_ratio=0.70,
        deadband_offset_yaw=14,
        kp_yaw=85.0,
        kd_yaw=16.0,
        lead_time_s=0.10,
        max_lead_norm=0.25,
        lead_min_locked_frames=1,
    )
    t0 = now_ns()
    tel = _ok_tel(t0)

    def _dec(ts: int, ex: float, vx_px_s: float) -> SafetyDecision:
        d = _make_decision(ts, ex=ex, ey=0.0)
        st = TargetState(**{**d.validated_state.__dict__, "velocity_px_s": (vx_px_s, 0.0)})
        return SafetyDecision(d.mode, d.allow_sim_control, d.reasons, d.frame_age_ms, st)

    ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=1)
    ctrl.step(_dec(t0, 0.45, 0.0), telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()
    s1 = ctrl.step(_dec(t0 + 40_000_000, 0.45, 0.0), telemetry=tel, now_t_ns=t0 + 40_000_000)
    assert s1.rc.yaw > 20

    # Target still strictly RIGHT (ex=+0.18 > dz_exit=0.049), moving fast left (-1440 px/s -> lead=-0.25)
    # Without anti-reversal clamp, ex_ctrl = 0.18 - 0.25 = -0.07 + strong negative kd would kick yaw <= -14!
    s2 = ctrl.step(_dec(t0 + 80_000_000, 0.18, -1440.0), telemetry=tel, now_t_ns=t0 + 80_000_000)
    assert s2.rc.yaw >= 0, f"Anti-reversal violated: got yaw={s2.rc.yaw} while ex=+0.18"


def test_log_depth_fb_is_scale_invariant_across_standoff_distances() -> None:
    """ISS-001: Same relative 20% distance ratio produces identical fb at d_target=0.20 and 0.55."""
    cfg = FlightControlConfig(
        use_continuous_deadband=True,
        use_log_depth=True,
        anti_reversal_clamp=True,
        slew_rate_per_tick=100,
        deadzone_log_depth=0.085,
        kp_log_dist=55.0,
        kd_log_dist=0.0,
        deadband_offset_fb=14,
        max_fb=40,
        max_brake_fb=30,
    )
    t0 = now_ns()
    tel = _ok_tel(t0)

    def _run_case(d_target: float, scale_factor: float) -> int:
        ctrl = VisualServoingController(cfg, dry_run=True, initial_stage=3)
        ctrl.d_target = d_target
        ctrl.d_brake = 0.92  # keep below brake to test proportional log-depth law
        # Box with diagonal = d * 1200 (4:3 ratio -> w = 0.8*diag, h = 0.6*diag)
        diag = d_target * scale_factor * 1200.0
        dec = _make_decision(t0, ex=0.0, ey=0.0, box_w=0.8 * diag, box_h=0.6 * diag)
        ctrl.step(dec, telemetry=tel, now_t_ns=t0)
        ctrl.request_takeoff()
        ctrl.request_toggle_auto_follow()
        snap = ctrl.step(dec, telemetry=tel, now_t_ns=t0 + 50_000_000)
        return snap.rc.fb

    fb_far_closer = _run_case(d_target=0.20, scale_factor=1.25)
    fb_near_closer = _run_case(d_target=0.55, scale_factor=1.25)
    assert fb_far_closer < 0
    assert fb_far_closer == fb_near_closer

    # Inside relative ±5% jitter at close range d_target=0.55 -> strictly quiet (0)
    assert _run_case(d_target=0.55, scale_factor=1.05) == 0


def test_exit_direction_recovery_is_opt_in_and_imu_and_time_bounded() -> None:
    """ISS-002: Exit recovery is OFF by default, and when ON stays strictly yaw-only + IMU/time bounded."""
    t0 = now_ns()

    def _exit_dec(ts: int) -> SafetyDecision:
        d = _make_decision(ts, status=TargetStatus.EXIT_BOUNDARY, mode=SafetyMode.DEGRADED, track_id=None)
        st = TargetState(
            **{
                **d.validated_state.__dict__,
                "bbox_raw_xyxy": None,
                "bbox_smooth_xyxy": None,
                "center_norm_xy": None,
                "exit_direction_xy": (350.0, 0.0),
            }
        )
        return SafetyDecision(SafetyMode.DEGRADED, True, ("target_exit_boundary",), 35.0, st)

    # 1. Default (disabled) -> immediate FAILSAFE_HOVER
    ctrl_off = VisualServoingController(FlightControlConfig(slew_rate_per_tick=100), dry_run=True, initial_stage=3)
    ctrl_off.step(_make_decision(t0, ex=0.5, ey=0.0), telemetry=_ok_tel(t0), now_t_ns=t0)
    ctrl_off.request_takeoff()
    ctrl_off.request_toggle_auto_follow()
    s_off = ctrl_off.step(_exit_dec(t0 + 50_000_000), telemetry=_ok_tel(t0 + 50_000_000), now_t_ns=t0 + 50_000_000)
    assert s_off.mode == FlightMode.FAILSAFE_HOVER and s_off.rc == ZERO_RC

    # 2. Opt-in enabled -> yaw-only pan toward exit direction, capped by IMU delta-yaw AND max duration
    cfg_on = FlightControlConfig(
        slew_rate_per_tick=100,
        exit_recovery_enabled=True,
        exit_recovery_max_s=0.8,
        exit_recovery_max_yaw_deg=25.0,
        exit_recovery_yaw_rc=24,
    )
    ctrl_on = VisualServoingController(cfg_on, dry_run=True, initial_stage=3)
    tel0 = TelemetrySnapshot(rx_ns=t0, battery_pct=85, temph_c=58, height_cm=120, tof_cm=120, yaw_deg=10.0)
    ctrl_on.step(_make_decision(t0, ex=0.5, ey=0.0), telemetry=tel0, now_t_ns=t0)
    ctrl_on.request_takeoff()
    ctrl_on.request_toggle_auto_follow()

    tel1 = TelemetrySnapshot(rx_ns=t0 + 50_000_000, battery_pct=85, temph_c=58, height_cm=120, tof_cm=120, yaw_deg=12.0)
    s_rec = ctrl_on.step(_exit_dec(t0 + 50_000_000), telemetry=tel1, now_t_ns=t0 + 50_000_000)
    assert s_rec.mode == FlightMode.AUTO_FOLLOW
    assert s_rec.rc == RCCommand(lr=0, fb=0, ud=0, yaw=24)
    assert any("exit_recovery_pan" in r for r in s_rec.reasons)

    # IMU turns +28 deg (>= 25 deg cap) -> immediate stop to FAILSAFE_HOVER!
    tel2 = TelemetrySnapshot(rx_ns=t0 + 250_000_000, battery_pct=85, temph_c=58, height_cm=120, tof_cm=120, yaw_deg=40.0)
    s_cap = ctrl_on.step(_exit_dec(t0 + 250_000_000), telemetry=tel2, now_t_ns=t0 + 250_000_000)
    assert s_cap.mode == FlightMode.FAILSAFE_HOVER and s_cap.rc == ZERO_RC

    # Also verify time-bound cap when IMU yaw stays constant (t + 0.9s > 0.8s max)
    ctrl_t = VisualServoingController(cfg_on, dry_run=True, initial_stage=3)
    ctrl_t.step(_make_decision(t0, ex=0.5, ey=0.0), telemetry=tel0, now_t_ns=t0)
    ctrl_t.request_takeoff()
    ctrl_t.request_toggle_auto_follow()
    s_t1 = ctrl_t.step(_exit_dec(t0 + 50_000_000), telemetry=tel1, now_t_ns=t0 + 50_000_000)
    assert s_t1.rc.yaw == 24
    tel_late = TelemetrySnapshot(rx_ns=t0 + 950_000_000, battery_pct=85, temph_c=58, height_cm=120, tof_cm=120, yaw_deg=12.0)
    s_t2 = ctrl_t.step(_exit_dec(t0 + 950_000_000), telemetry=tel_late, now_t_ns=t0 + 950_000_000)
    assert s_t2.mode == FlightMode.FAILSAFE_HOVER and s_t2.rc == ZERO_RC


def test_tracker_anchor_area_blocks_two_hop_scale_creep() -> None:
    """ISS-003: Reproduces 201408 2-hop scale creep (0.069 -> 0.155 -> 0.322) and verifies rejection."""
    from tello_tracker.config import CMCConfig, TrackerConfig
    from tello_tracker.tracker.trackers import OCSORT
    from tello_tracker.types import Detection, DetectionBatch

    tcfg = TrackerConfig(
        track_high_thresh=0.35,
        track_low_thresh=0.14,
        new_track_thresh=0.40,
        low_det_sanity_conf=0.28,
        low_det_max_area_ratio=0.45,
        low_det_max_scale_ratio=2.3,
    )
    trk = OCSORT(tcfg, CMCConfig(enabled=False))
    t0 = now_ns()

    # Frame 1: High-conf clean drone (240x200 => area = 48,000, ar = 0.069)
    b1 = DetectionBatch(1, t0, (Detection(360.0, 260.0, 600.0, 460.0, 0.78, 0),), 10.0, 0.5)
    tl1 = trk.update(b1, None, 960, 720)
    assert len(tl1.tracks) == 1

    # Frame 2: Low-conf step-1 creep (350x290 => 101,500 = 2.11x < 2.3x, allowed if overlapping)
    b2 = DetectionBatch(2, t0 + 33_000_000, (Detection(305.0, 215.0, 655.0, 505.0, 0.20, 0),), 10.0, 0.5)
    trk.update(b2, None, 960, 720)

    # Frame 3: Low-conf step-2 creep (510x420 => 214,200 = 2.11x of step 1, BUT 4.46x of anchor_area!)
    b3 = DetectionBatch(3, t0 + 66_000_000, (Detection(225.0, 150.0, 735.0, 570.0, 0.19, 0),), 10.0, 0.5)
    tl3 = trk.update(b3, None, 960, 720)
    assert len(tl3.tracks) == 1
    assert tl3.tracks[0].time_since_update >= 1, "2-hop scale creep must be rejected by anchor_area!"
    assert tl3.tracks[0].width < 430.0


def test_multi_target_click_to_lock_gated_handover_and_proximity_shield() -> None:
    """ISS-004: Click-to-Lock, spatial+appearance gated handover, and Multi-Object Proximity Shield."""
    from tello_tracker.config import EstimationConfig
    from tello_tracker.estimation.state_estimator import TargetStateEstimator
    from tello_tracker.tracker.cmc import IDENTITY_2X3
    from tello_tracker.types import CMCResult, Track, TrackList

    # 1. Mouse panel left-click on video pane invokes on_select_target(x, y)
    clicked: list[tuple[int, int]] = []
    ctrl = VisualServoingController(
        FlightControlConfig(slew_rate_per_tick=100, d_target=0.14, d_brake=0.30),
        dry_run=True,
        initial_stage=3,
    )
    panel = MouseControlPanelLogic(
        callbacks=FlightHUDCallbacks(
            on_takeoff=ctrl.request_takeoff,
            on_toggle_auto=ctrl.request_toggle_auto_follow,
            on_hover=ctrl.request_hover,
            on_land=ctrl.request_land,
            on_emergency=ctrl.request_emergency,
            on_set_stage=ctrl.set_stage,
            on_set_dist=ctrl.calibrate_target_distance,
            on_manual_nudge=ctrl.set_manual_nudge,
            on_select_target=lambda x, y: (clicked.append((x, y)), (True, "locked"))[1],
        ),
    )
    assert panel.handle_mouse_event(MOUSE_LBUTTON_DOWN, 220, 310) == "select_target"
    assert clicked == [(220, 310)]

    # 2. Estimator Click-to-Lock + Spatially & Appearance-Gated Zombie Handover
    est = TargetStateEstimator(
        EstimationConfig(
            zombie_handover_miss_frames=2,
            zombie_handover_min_conf=0.38,
            zombie_handover_persistent_hits=3,
            zombie_handover_persistent_conf=0.22,
            zombie_handover_max_dist_ratio=0.30,
            zombie_handover_min_appearance_sim=0.45,
        ),
        frame_w=960,
        frame_h=720,
    )
    cmc_off = CMCResult(matrix=IDENTITY_2X3.copy(), applied=False, reason="off")
    red_sig = (1.0, 0.0, 0.0, 0.0)
    blue_sig = (0.0, 0.0, 1.0, 0.0)
    t0 = now_ns()

    t1 = Track(1, 150, 280, 270, 380, 0.0, 0.0, 0.80, 0, age=5, hits=5, time_since_update=0, appearance=red_sig)
    t2 = Track(2, 700, 280, 820, 380, 0.0, 0.0, 0.88, 0, age=5, hits=5, time_since_update=0, appearance=blue_sig)
    est.update(TrackList(1, t0, (t1, t2), cmc_off, 0.2, 1.0))

    ok_sel, _ = est.select_track_at_pixel(210, 330)
    assert ok_sel is True and est.primary_track_id == 1

    # Track 1 misses 2 frames while distant blue Track 2 is live -> MUST NOT hijack onto Track 2!
    t1_miss = Track(1, 150, 280, 270, 380, 0.0, 0.0, 0.80, 0, age=7, hits=5, time_since_update=2, appearance=red_sig)
    st_hold = est.update(TrackList(2, t0 + 66_000_000, (t1_miss, t2), cmc_off, 0.2, 1.0))
    assert st_hold.track_id == 1

    # Persistent nearby same-appearance Track 3 (hits=3, conf=0.25) -> clean Zombie Handover!
    t3_near = Track(3, 175, 290, 295, 390, 0.0, 0.0, 0.25, 0, age=3, hits=3, time_since_update=0, appearance=red_sig)
    st_rec = est.update(TrackList(3, t0 + 99_000_000, (t1_miss, t2, t3_near), cmc_off, 0.2, 1.0))
    assert st_rec.track_id == 3 and st_rec.status == TargetStatus.LOCKED

    # 3. Multi-Object Proximity Shield: Primary Track A is far (d=0.14), Track B intrudes close (d=0.45 >= 0.30)
    dec_a = _make_decision(t0, ex=0.0, ey=0.0, box_w=135.0, box_h=100.0, track_id=1)
    tel = _ok_tel(t0)
    ctrl.step(dec_a, telemetry=tel, now_t_ns=t0)
    ctrl.request_takeoff()
    ctrl.request_toggle_auto_follow()

    trk_a = Track(1, 412, 310, 547, 410, 0.0, 0.0, 0.85, 0, age=5, hits=5, time_since_update=0)
    # Giant background FP (>50% frame area) must NOT spuriously trigger secondary proximity shield
    trk_giant_fp = Track(9, 110, 65, 960, 527, 0.0, 0.0, 0.46, 0, age=4, hits=4, time_since_update=0)
    s_no_fp = ctrl.step(dec_a, telemetry=tel, now_t_ns=t0 + 40_000_000, all_tracks=(trk_a, trk_giant_fp))
    assert s_no_fp.proximity_brake_active is False

    trk_b_close = Track(2, 260, 190, 690, 520, 0.0, 0.0, 0.72, 0, age=4, hits=4, time_since_update=0)
    s_shield = ctrl.step(dec_a, telemetry=tel, now_t_ns=t0 + 80_000_000, all_tracks=(trk_a, trk_b_close))
    assert s_shield.proximity_brake_active is True
    assert s_shield.rc.fb < 0
    assert any("multi_target_proximity_shield" in r for r in s_shield.reasons)

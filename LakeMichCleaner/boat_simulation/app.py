"""Dark-mode Tk desktop dashboard for the exported skimmer PPO policy."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np

from .policy import BoatPolicy, default_weights_path
from .simulation import (
    CAMERA_FOV,
    CAMERA_RANGE_M,
    NET_OFFSET_M,
    OBSTACLE_WARNING_M,
    STEP_SECONDS,
    BoatSimulation,
)


BG = "#000000"
PANEL = "#0a0a0a"
GRID = "#292929"
MUTED = "#999999"
WHITE = "#f2f2f2"
CYAN = WHITE
GREEN = "#b8b8b8"
AMBER = WHITE
CORAL = WHITE
PLOT_PURPLE = WHITE
SIMULATION_DT_MS = 100


def _format_milliseconds(value: float) -> str:
    return f"{value:.2f} ms" if value < 10 else f"{value:.1f} ms"


def _consume_simulation_ticks(elapsed_ms: int, accumulated_ms: int) -> tuple[int, int]:
    accumulated_ms += elapsed_ms
    ticks = min(3, accumulated_ms // SIMULATION_DT_MS)
    return int(ticks), accumulated_ms - int(ticks) * SIMULATION_DT_MS


class BoatSimApp:
    def __init__(self, root: tk.Tk, policy_path: Path) -> None:
        self.root = root
        self.policy = BoatPolicy.from_header(policy_path)
        self.sim = BoatSimulation(self.policy)
        self.running = False
        self.last_tick_ms = 0
        self.accumulated_ms = 0
        self.current_speed = tk.DoubleVar(value=1.2)
        self.current_angle = tk.DoubleVar(value=80.0)
        self.run_button: ttk.Button

        root.title("BOAT SIM // POLICY")
        root.geometry("1280x840")
        root.minsize(1080, 700)
        root.configure(bg=BG)
        self._style()
        self._layout(policy_path)
        self._render()
        self.root.after(33, self._tick)

    def _style(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TButton",
            background="#161616",
            foreground=WHITE,
            borderwidth=0,
            padding=(12, 8),
            font=("Consolas", 10, "bold"),
        )
        style.map(
            "TButton",
            background=[("active", "#303030"), ("disabled", "#111111")],
            foreground=[("disabled", MUTED)],
        )
        style.configure("TScale", background=PANEL, troughcolor="#303030")

    def _layout(self, policy_path: Path) -> None:
        header = tk.Frame(self.root, bg=BG, padx=20, pady=14)
        header.pack(fill="x")
        title_block = tk.Frame(header, bg=BG)
        title_block.pack(side="left", fill="x", expand=True)
        tk.Label(
            title_block,
            text="> BOAT SIM // PPO POLICY",
            bg=BG,
            fg=WHITE,
            font=("Consolas", 16, "bold"),
        ).pack(anchor="w")

        controls = tk.Frame(header, bg=BG)
        controls.pack(side="right")
        self.run_button = ttk.Button(controls, text="START", command=self._toggle_run)
        self.run_button.pack(side="left", padx=4)
        ttk.Button(controls, text="RESET", command=self._reset).pack(
            side="left", padx=4
        )

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 10))
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self.world = tk.Canvas(
            body,
            bg="#050505",
            highlightthickness=1,
            highlightbackground="#555555",
            height=620,
        )
        self.world.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.sidebar = tk.Frame(
            body,
            bg=PANEL,
            width=365,
            highlightthickness=1,
            highlightbackground="#555555",
        )
        self.sidebar.grid(row=0, column=1, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self._build_sidebar()

        chart_panel = tk.Frame(
            self.root,
            bg=PANEL,
            highlightthickness=1,
            highlightbackground="#555555",
            padx=14,
            pady=8,
        )
        chart_panel.pack(fill="x", padx=16, pady=(0, 8))
        chart_header = tk.Frame(chart_panel, bg=PANEL)
        chart_header.pack(fill="x")
        tk.Label(
            chart_header,
            text="ROLLING CROSS-TRACK ERROR",
            bg=PANEL,
            fg=WHITE,
            font=("Consolas", 9, "bold"),
        ).pack(side="left")
        tk.Label(
            chart_header,
            text="meters  ·  last 30 seconds",
            bg=PANEL,
            fg=MUTED,
            font=("Consolas", 9),
        ).pack(side="right")
        self.chart = tk.Canvas(
            chart_panel,
            height=132,
            bg="#050505",
            highlightthickness=0,
        )
        self.chart.pack(fill="x", pady=(4, 0))

        footer = tk.Frame(self.root, bg=BG, padx=18)
        footer.pack(fill="x", pady=(0, 10))
        tk.Label(
            footer,
            text=f"POLICY WEIGHTS  {policy_path.name}     ·     "
            "10 → 32 → 32 → 2  ·  exact exported tanh MLP",
            bg=BG,
            fg=MUTED,
            font=("Consolas", 9),
        ).pack(side="left")
        self.status_label = tk.Label(
            footer,
            text="PAUSED / READY",
            bg=BG,
            fg=AMBER,
            font=("Consolas", 9, "bold"),
        )
        self.status_label.pack(side="right")

    def _build_sidebar(self) -> None:
        content = tk.Frame(self.sidebar, bg=PANEL, padx=16, pady=14)
        content.pack(fill="both", expand=True)
        self._section(content, "TELEMETRY")
        self.metric_labels: dict[str, tk.Label] = {}
        self._metric_row(content, "HEADING ERROR", "heading", "°")
        self._metric_row(content, "CROSS-TRACK ERROR", "cross_track", "m")
        self._metric_row(content, "GROUND VELOCITY", "velocity", "m/s")
        self._metric_row(content, "INFERENCE LATENCY", "latency", "ms")

        self._section(content, "THRUST")
        self.thruster_canvases = []
        for name in ("LEFT THRUSTER", "RIGHT THRUSTER"):
            label = tk.Label(
                content,
                text=name,
                bg=PANEL,
                fg=MUTED,
                font=("Consolas", 8, "bold"),
            )
            label.pack(anchor="w", pady=(4, 0))
            gauge = tk.Canvas(
                content,
                height=44,
                bg=PANEL,
                highlightthickness=0,
            )
            gauge.pack(fill="x")
            self.thruster_canvases.append(gauge)

        self.action_label = tk.Label(
            content,
            text="POLICY OUTPUT  ·  1000–1500 μs safe range",
            bg=PANEL,
            fg=CYAN,
            font=("Consolas", 9),
        )
        self.action_label.pack(anchor="w", pady=(0, 6))

        self._section(content, "CURRENT")
        self._slider_row(content, "Current speed", self.current_speed, 0.0, 1.8, 0.1)
        self._slider_row(content, "Current angle vs route", self.current_angle, -180, 180, 1)
        self.current_readout = tk.Label(
            content,
            text="",
            bg=PANEL,
            fg=CORAL,
            font=("Consolas", 9, "bold"),
        )
        self.current_readout.pack(anchor="w", pady=(0, 8))

        self._section(content, "SENSORS / MISSION")
        self.sensor_label = tk.Label(
            content,
            text="",
            justify="left",
            anchor="w",
            bg=PANEL,
            fg=WHITE,
            font=("Consolas", 9),
        )
        self.sensor_label.pack(fill="x")

    @staticmethod
    def _section(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=PANEL,
            fg=CYAN,
            font=("Consolas", 9, "bold"),
        ).pack(anchor="w", pady=(8, 5))

    def _metric_row(self, parent: tk.Widget, title: str, key: str, unit: str) -> None:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=2)
        tk.Label(
            row, text=title, bg=PANEL, fg=MUTED, font=("Consolas", 8, "bold")
        ).pack(side="left")
        value = tk.Label(
            row, text=f"— {unit}", bg=PANEL, fg=WHITE, font=("Consolas", 11, "bold")
        )
        value.pack(side="right")
        self.metric_labels[key] = value

    def _slider_row(
        self,
        parent: tk.Widget,
        title: str,
        variable: tk.DoubleVar,
        low: float,
        high: float,
        resolution: float,
    ) -> None:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=(3, 0))
        value_label = tk.Label(
            row,
            text="",
            width=8,
            bg=PANEL,
            fg=WHITE,
            font=("Consolas", 9),
        )
        tk.Label(row, text=title, bg=PANEL, fg=MUTED, font=("Consolas", 8)).pack(
            side="left"
        )
        value_label.pack(side="right")
        slider = ttk.Scale(
            parent,
            from_=low,
            to=high,
            variable=variable,
            command=lambda value: value_label.config(
                text=f"{float(value):.1f}" if resolution < 1 else f"{float(value):.0f}°"
            ),
        )
        slider.pack(fill="x", pady=(0, 4))
        value_label.config(
            text=f"{variable.get():.1f}" if resolution < 1 else f"{variable.get():.0f}°"
        )

    def _toggle_run(self) -> None:
        self.running = not self.running
        self.last_tick_ms = int(self.root.tk.call("clock", "milliseconds"))
        self.accumulated_ms = 0
        self.run_button.config(text="PAUSE" if self.running else "START")
        self.status_label.config(
            text="RUNNING" if self.running else "PAUSED",
            fg=GREEN if self.running else AMBER,
        )

    def _reset(self) -> None:
        self.running = False
        self.accumulated_ms = 0
        self.sim.reset()
        self.run_button.config(text="START")
        self.status_label.config(text="PAUSED / RESET", fg=AMBER)
        self._render()

    def _tick(self) -> None:
        now = int(self.root.tk.call("clock", "milliseconds"))
        elapsed_ms = max(0, min(now - self.last_tick_ms, 250))
        self.last_tick_ms = now
        if self.running:
            ticks, self.accumulated_ms = _consume_simulation_ticks(
                elapsed_ms, self.accumulated_ms
            )
            for _ in range(ticks):
                self.sim.current_speed = self.current_speed.get()
                self.sim.current_relative_angle = self.current_angle.get()
                self.sim.step()
            if ticks:
                self._render()
        self.root.after(33, self._tick)

    def _render(self) -> None:
        self.sim.current_speed = self.current_speed.get()
        self.sim.current_relative_angle = self.current_angle.get()
        self._draw_world()
        self._draw_sidebar()
        self._draw_chart()

    def _world_transform(self, x: float, y: float, scale: float, cx: float, cy: float):
        sx = cx + (x - self.sim.position[0]) * scale
        sy = cy - (y - self.sim.position[1]) * scale
        return sx, sy

    def _draw_world(self) -> None:
        canvas = self.world
        canvas.delete("all")
        width = max(canvas.winfo_width(), 760)
        height = max(canvas.winfo_height(), 500)
        cx, cy = width / 2, height / 2
        scale = min(width / 30.0, height / 17.0, 35.0)
        self._draw_grid(width, height, cx, cy, scale)
        self._draw_route(cx, cy, scale)
        obstacle, obstacle_distance, obstacle_bearing = self.sim.nearest_obstacle()
        in_sensor_cone = (
            obstacle is not None
            and abs(obstacle_bearing) <= CAMERA_FOV / 2.0
            and obstacle_distance <= CAMERA_RANGE_M
        )
        ray_color = (
            CORAL
            if in_sensor_cone and obstacle_distance < OBSTACLE_WARNING_M * 0.55
            else AMBER
            if in_sensor_cone and obstacle_distance < OBSTACLE_WARNING_M
            else GREEN
        )
        self._draw_camera_fov(cx, cy, scale, ray_color)
        self._draw_targets(cx, cy, scale)
        self._draw_obstacles(cx, cy, scale, ray_color, in_sensor_cone)
        self._draw_vectors(cx, cy, scale)
        self._draw_boat(cx, cy, scale)
        self._draw_world_hud(width, height, ray_color, in_sensor_cone, obstacle_distance)

    def _draw_grid(self, width: int, height: int, cx: float, cy: float, scale: float):
        canvas = self.world
        half_w = width / (2 * scale) + 2
        half_h = height / (2 * scale) + 2
        for offset in range(-int(half_w), int(half_w) + 1, 2):
            x, _ = self._world_transform(
                self.sim.position[0] + offset,
                self.sim.position[1],
                scale,
                cx,
                cy,
            )
            canvas.create_line(x, 0, x, height, fill=GRID, width=1)
        for offset in range(-int(half_h), int(half_h) + 1, 2):
            _, y = self._world_transform(
                self.sim.position[0],
                self.sim.position[1] + offset,
                scale,
                cx,
                cy,
            )
            canvas.create_line(0, y, width, y, fill=GRID, width=1)
        canvas.create_text(
            14,
            12,
            anchor="nw",
            text="TOP-DOWN  ·  HULL INERTIA  ·  WATER-FRAME CURRENT",
            fill=MUTED,
            font=("Consolas", 9, "bold"),
        )
        canvas.create_text(
            14,
            height - 14,
            anchor="sw",
            text="GRID 2 m",
            fill=MUTED,
            font=("Consolas", 8),
        )

    def _draw_route(self, cx: float, cy: float, scale: float) -> None:
        hx, hy = self._world_transform(*self.sim.home, scale, cx, cy)
        self.world.create_oval(hx - 6, hy - 6, hx + 6, hy + 6, fill=WHITE, outline="")
        self.world.create_text(hx + 13, hy + 12, text="HOME", fill=MUTED, anchor="nw", font=("Consolas", 8))

    def _draw_camera_fov(self, cx: float, cy: float, scale: float, color: str) -> None:
        origin = self.sim.position
        forward = np.asarray(
            [math.cos(self.sim.heading), math.sin(self.sim.heading)],
            dtype=np.float64,
        )
        bow = origin + 0.48 * forward
        points = [self._world_transform(*bow, scale, cx, cy)]
        for index in range(25):
            relative = -CAMERA_FOV / 2.0 + CAMERA_FOV * index / 24
            end = bow + CAMERA_RANGE_M * np.asarray(
                [
                    math.cos(self.sim.heading + relative),
                    math.sin(self.sim.heading + relative),
                ]
            )
            points.append(self._world_transform(*end, scale, cx, cy))
        self.world.create_polygon(
            *[coord for point in points for coord in point],
            fill=color,
            stipple="gray25",
            outline="",
        )
        self.world.create_line(
            *points[0],
            *points[1],
            fill=color,
            dash=(3, 4),
            width=1,
        )
        self.world.create_line(
            *points[0],
            *points[-1],
            fill=color,
            dash=(3, 4),
            width=1,
        )

    def _draw_targets(self, cx: float, cy: float, scale: float) -> None:
        nearest, _, _ = self.sim.nearest_obstacle()
        del nearest
        visible_index, _, _ = self.sim._visible_target()
        for index, target in enumerate(self.sim.targets):
            x, y = self._world_transform(*target, scale, cx, cy)
            color = AMBER if index == visible_index else CYAN
            self.world.create_oval(
                x - 7,
                y - 7,
                x + 7,
                y + 7,
                fill=color,
                outline=WHITE,
                width=1,
            )
            self.world.create_oval(x - 12, y - 12, x + 12, y + 12, outline=color, dash=(2, 3))

    def _draw_obstacles(
        self, cx: float, cy: float, scale: float, ray_color: str, in_sensor_cone: bool
    ) -> None:
        for obstacle in self.sim.obstacles:
            x, y = self._world_transform(*obstacle.position, scale, cx, cy)
            radius = obstacle.radius * scale
            color = ray_color if in_sensor_cone else MUTED
            self.world.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill="#161616",
                outline=color,
                width=2,
            )
            self.world.create_text(
                x,
                y,
                text="●",
                fill=color,
                font=("Consolas", 11, "bold"),
            )

        forward = np.asarray(
            [math.cos(self.sim.heading), math.sin(self.sim.heading)],
            dtype=np.float64,
        )
        origin = self.sim.position + 0.48 * forward
        for relative in (-CAMERA_FOV / 2, 0, CAMERA_FOV / 2):
            endpoint = origin + CAMERA_RANGE_M * np.asarray(
                [
                    math.cos(self.sim.heading + relative),
                    math.sin(self.sim.heading + relative),
                ]
            )
            start_xy = self._world_transform(*origin, scale, cx, cy)
            end_xy = self._world_transform(*endpoint, scale, cx, cy)
            self.world.create_line(*start_xy, *end_xy, fill=ray_color, dash=(5, 5), width=1)

    def _draw_vectors(self, cx: float, cy: float, scale: float) -> None:
        canvas = self.world
        boat_pos = self.sim.position
        forward = np.asarray(
            [math.cos(self.sim.heading), math.sin(self.sim.heading)],
            dtype=np.float64,
        )
        heading_end = boat_pos + 2.2 * forward
        hx, hy = self._world_transform(*heading_end, scale, cx, cy)
        bx, by = self._world_transform(*boat_pos, scale, cx, cy)
        canvas.create_line(bx, by, hx, hy, fill=CYAN, width=3, arrow=tk.LAST)

        target_vector, target_label = self.sim.target_bearing_vector()
        target_end = boat_pos + target_vector / max(float(np.linalg.norm(target_vector)), 1e-6) * 2.8
        tx, ty = self._world_transform(*target_end, scale, cx, cy)
        canvas.create_line(bx, by, tx, ty, fill=CORAL, width=2, arrow=tk.LAST)
        canvas.create_text(tx + 5, ty - 8, text=f"{target_label} BEARING", anchor="sw", fill=CORAL, font=("Consolas", 8, "bold"))

        current = self.sim.current_vector
        current_origin = boat_pos + 0.55 * self.sim.path_normal
        current_end = current_origin + current * 2.15
        sx, sy = self._world_transform(*current_origin, scale, cx, cy)
        ex, ey = self._world_transform(*current_end, scale, cx, cy)
        canvas.create_line(sx, sy, ex, ey, fill=AMBER, width=4, arrow=tk.LAST)
        label_x, label_y = (sx + ex) / 2, (sy + ey) / 2
        canvas.create_text(
            label_x,
            label_y - 13,
            text=f"{self.sim.current_speed:.1f} m/s CROSS-CURRENT",
            fill=AMBER,
            font=("Consolas", 9, "bold"),
        )

    def _draw_boat(self, cx: float, cy: float, scale: float) -> None:
        forward = np.asarray([math.cos(self.sim.heading), math.sin(self.sim.heading)])
        left = np.asarray([-forward[1], forward[0]])
        center = self.sim.position
        local_points = (
            center + 0.55 * forward,
            center + 0.20 * forward + 0.28 * left,
            center - 0.46 * forward + 0.28 * left,
            center - 0.50 * forward,
            center - 0.46 * forward - 0.28 * left,
            center + 0.20 * forward - 0.28 * left,
        )
        coords = [
            value
            for point in local_points
            for value in self._world_transform(*point, scale, cx, cy)
        ]
        self.world.create_polygon(
            *coords,
            fill="#101010",
            outline=CYAN,
            width=3,
        )
        bow = center + 0.43 * forward
        stern = center - 0.42 * forward
        for side in (-1, 1):
            net = stern + side * NET_OFFSET_M * left
            nx, ny = self._world_transform(*net, scale, cx, cy)
            self.world.create_oval(nx - 4, ny - 4, nx + 4, ny + 4, fill=AMBER, outline="")
        bx, by = self._world_transform(*bow, scale, cx, cy)
        self.world.create_oval(bx - 3, by - 3, bx + 3, by + 3, fill=WHITE, outline="")
        cxp, cyp = self._world_transform(*center, scale, cx, cy)
        self.world.create_text(
            cxp + 1,
            cyp + 23,
            text="BOOGIE BOARD",
            fill=WHITE,
            font=("Consolas", 8, "bold"),
        )

    def _draw_world_hud(
        self,
        width: int,
        height: int,
        ray_color: str,
        in_sensor_cone: bool,
        obstacle_distance: float,
    ) -> None:
        state = "RETURN TO HOME" if self.sim.return_mode else "TRASH INTERCEPT"
        if self.sim.last_collision:
            state = "OBSTACLE CONTACT"
        self.world.create_text(
            width - 16,
            15,
            anchor="ne",
            text=f"{state}  ·  {self.sim.collected}/{self.sim.total_targets} SCOOPED",
            fill=WHITE,
            font=("Consolas", 9, "bold"),
        )
        if in_sensor_cone:
            distance_text = f"{obstacle_distance:.1f} m"
            warning = "HAZARD" if obstacle_distance < OBSTACLE_WARNING_M else "OBSTACLE IN FOV"
        else:
            distance_text = "CLEAR"
            warning = "SENSOR RAYS · NOMINAL"
        self.world.create_text(
            width - 16,
            34,
            anchor="ne",
            text=f"{warning}  {distance_text}",
            fill=ray_color,
            font=("Consolas", 9, "bold"),
        )
        heading = math.degrees(self.sim.heading) % 360
        self.world.create_text(
            width - 16,
            height - 14,
            anchor="se",
            text=f"SIM IMU HEADING  {heading:05.1f}°",
            fill=CYAN,
            font=("Consolas", 9, "bold"),
        )

    def _draw_sidebar(self) -> None:
        s = self.sim
        self.metric_labels["heading"].config(
            text=f"{s.heading_error_degrees:+.1f}°"
        )
        self.metric_labels["cross_track"].config(
            text=f"{s.cross_track_error:+.2f} m",
            fg=CORAL if abs(s.cross_track_error) > 1.0 else WHITE,
        )
        self.metric_labels["velocity"].config(text=f"{s.ground_speed:.2f} m/s")
        self.metric_labels["latency"].config(text=_format_milliseconds(s.inference_ms))
        for gauge, output in zip(self.thruster_canvases, s.last_action):
            self._draw_gauge(gauge, float(output))
        left_pwm = 1000 + int(round(float(s.last_action[0]) * 500))
        right_pwm = 1000 + int(round(float(s.last_action[1]) * 500))
        self.action_label.config(
            text=f"POLICY · L {left_pwm} μs  /  R {right_pwm} μs  ·  forward-only"
        )
        obstacle, distance, bearing = s.nearest_obstacle()
        if obstacle is not None and abs(bearing) <= CAMERA_FOV / 2 and distance < CAMERA_RANGE_M:
            obstacle_state = f"{obstacle.label}  {distance:.1f} m  ·  RAYS ACTIVE"
            obstacle_color = CORAL if distance < OBSTACLE_WARNING_M * 0.55 else AMBER
        else:
            obstacle_state = "FOV CLEAR  ·  RAYS NOMINAL"
            obstacle_color = GREEN
        mode = "RETURN" if s.return_mode else "COLLECT"
        target = "VISIBLE" if s.last_target_visible else "OUT OF FOV"
        self.sensor_label.config(
            fg=WHITE,
            text=(
                f"CAMERA FOV       65° / {CAMERA_RANGE_M:.0f} m\n"
                f"TARGET            {target}\n"
                f"OBSTACLE SENSOR   {obstacle_state}\n"
                f"MISSION           {mode} · {s.collected}/{s.total_targets} collected\n"
                f"TIME              {s.time:06.1f} s"
            ),
        )
        self.current_readout.config(
            text=f"VECTOR  {s.current_speed:.1f} m/s  ·  {s.current_relative_angle:+.0f}° vs route"
        )

    @staticmethod
    def _draw_gauge(canvas: tk.Canvas, output: float) -> None:
        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 44)
        mid = width / 2
        y0, y1 = 7, height - 12
        canvas.create_rectangle(2, y0, mid - 1, y1, fill="#222222", outline="")
        canvas.create_rectangle(mid + 1, y0, width - 2, y1, fill="#111111", outline="")
        canvas.create_line(mid, y0 - 2, mid, y1 + 1, fill=MUTED, width=1)
        fill_width = max(0, min(1, output)) * (width / 2 - 4)
        if fill_width:
            canvas.create_rectangle(
                mid + 2,
                y0 + 2,
                mid + 2 + fill_width,
                y1 - 2,
                fill=WHITE,
                outline="",
            )
        canvas.create_text(4, height - 1, anchor="sw", text="−100", fill=MUTED, font=("Consolas", 7))
        canvas.create_text(mid, height - 1, anchor="s", text="0", fill=MUTED, font=("Consolas", 7))
        canvas.create_text(width - 4, height - 1, anchor="se", text=f"+{output * 100:.0f}%", fill=WHITE, font=("Consolas", 8, "bold"))
        canvas.create_text(8, y0 + 1, anchor="nw", text="REV N/A", fill=MUTED, font=("Consolas", 7))

    def _draw_chart(self) -> None:
        canvas = self.chart
        canvas.delete("all")
        width = max(canvas.winfo_width(), 700)
        height = max(canvas.winfo_height(), 120)
        left, right, top, bottom = 48, width - 20, 10, height - 22
        for value in (-4, -2, 0, 2, 4):
            y = bottom - (value + 4) / 8 * (bottom - top)
            canvas.create_line(left, y, right, y, fill=GRID, dash=(2, 5))
            canvas.create_text(4, y, anchor="w", text=f"{value:+.0f}", fill=MUTED, font=("Consolas", 8))
        if len(self.sim.cross_track_history) < 2:
            canvas.create_text(
                (left + right) / 2,
                (top + bottom) / 2,
                text="Start simulation to populate the live response trace",
                fill=MUTED,
                font=("Consolas", 9),
            )
            return
        history = list(self.sim.cross_track_history)
        end_time = history[-1][0]
        start_time = max(0.0, end_time - 30.0)
        visible = [(time, value) for time, value in history if time >= start_time]
        if len(visible) < 2:
            return
        span = max(end_time - start_time, STEP_SECONDS)
        points = []
        for time, value in visible:
            x = left + (time - start_time) / span * (right - left)
            y = bottom - (max(-4.0, min(4.0, value)) + 4) / 8 * (bottom - top)
            points.extend((x, y))
        canvas.create_line(*points, fill=PLOT_PURPLE, width=2, smooth=True)
        canvas.create_text(
            right - 4,
            top + 2,
            anchor="ne",
            text=f"NOW  {self.sim.cross_track_error:+.2f} m",
            fill=PLOT_PURPLE,
            font=("Consolas", 8, "bold"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Path to the firmware-exported policy_weights.h.",
    )
    args = parser.parse_args()
    weights = args.weights.resolve() if args.weights else default_weights_path()
    if not weights.is_file():
        raise FileNotFoundError(f"Policy header does not exist: {weights}")
    root = tk.Tk()
    BoatSimApp(root, weights)
    root.mainloop()


if __name__ == "__main__":
    main()

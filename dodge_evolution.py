"""
진화 실험실: 톱날 피하기 (Dodge Evolution)
==========================================
점 500개가 유전 알고리즘으로 진화하면서 회전 톱날을 피해 목표까지 가는 법을 스스로 찾아내요.
아무도 길을 가르쳐 주지 않아요. 잘한 점의 움직임만 다음 세대로 이어질 뿐이에요.

실행 방법
    python dodge_evolution.py              # 화면으로 진화 과정 보기
    python dodge_evolution.py --level 2    # 2번 레벨부터 보기
    python dodge_evolution.py --train 1    # 화면 없이 1번 레벨을 빠르게 학습하고 결과만 출력

조작법
    Space        일시정지
    ↑ ↓          보는 속도 바꾸기
    F            빠른 진화 (화면을 생략하고 세대만 빠르게 넘김)
    B            챔피언(지난 세대 1등)만 보기
    1 / 2 / 3    레벨 바꾸기
    R            이 레벨 처음부터 다시
    Esc          종료

※ 한글 입력 상태에서는 F, B, R 키가 안 먹을 수 있어요. 한/영 키로 영어로 바꿔 주세요.
"""

import math
import sys
import time
import tkinter as tk
from collections import deque

import numpy as np


# ════════════════════════════════════════════════════════════
# 1. 설정 — 숫자를 바꿔 보면서 진화가 어떻게 달라지는지 실험해 보세요!
# ════════════════════════════════════════════════════════════
TILE = 30                       # 타일 한 칸 크기 (픽셀)
COLS, ROWS = 28, 16             # 맵 크기 (칸)
CANVAS_W, CANVAS_H = COLS * TILE, ROWS * TILE

AGENT_R = 5                     # 점 반지름
SAW_R = 8                       # 톱날 반지름
SPEED = 3.0                     # 점이 한 걸음에 움직이는 거리 (픽셀)

POPULATION = 500                # 한 세대의 점 개수
MAX_STEPS = 2000                # 한 세대에 최대로 움직일 수 있는 걸음 수
MOVE_HOLD = 4                   # 유전자 하나가 몇 걸음 동안 같은 방향을 유지할지
GENOME_LEN = MAX_STEPS // MOVE_HOLD   # 유전자 개수
START_STEPS = 60                # 1세대에 허락하는 걸음 수
STEP_INCREASE = 20              # 걸음 수를 한 번에 얼마나 늘릴지
INCREASE_EVERY = 2              # 몇 세대마다 걸음 수를 늘릴지 (분할 정복!)
TOURNAMENT = 4                  # 부모 고르기: 무작위로 몇 마리를 뽑아 그중 1등을 고를지
MUTATION_OLD = 0.003            # 이미 익힌 앞부분의 돌연변이 확률 (작게: 잘 배운 걸 지키려고)
MUTATION_NEW = 0.04             # 새로 늘어난 뒷부분의 돌연변이 확률 (크게: 새로운 길 탐색)
NEW_WINDOW = 60                 # "새로 늘어난 뒷부분"으로 보는 걸음 수
DEAD_PENALTY = 3                # 톱날에 부딪히면 점수에서 빼는 값

FINE = 10                       # 거리 계산용 격자 크기 (픽셀)

# 유전자 값 0~8 → 움직일 방향 (멈춤, →, ↘, ↓, ↙, ←, ↖, ↑, ↗)
_DIRS = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1),
                  (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=float)
DIR_VECTORS = _DIRS / np.maximum(1.0, np.hypot(_DIRS[:, 0], _DIRS[:, 1]))[:, None] * SPEED

# 색과 글꼴
KFONT = "Malgun Gothic"
BG = "#0b1020"
FLOOR, FLOOR_LINE = "#1b2440", "#25305a"
START_FILL, START_LINE = "#11433a", "#2fd3a0"
GOAL_FILL, GOAL_LINE = "#4a3a0c", "#ffcc33"
SAW_FILL, SAW_EDGE, SAW_PATH = "#ff6b3d", "#ffd2bf", "#3a2b45"
AGENT_FILL, REACHED_FILL, CHAMP_FILL = "#5dffc0", "#ffd23f", "#ffffff"
PANEL_BG, TEXT, DIM = "#141a2e", "#e8ecf8", "#8a93b2"


# ════════════════════════════════════════════════════════════
# 2. 레벨 — 맵은 글자로 그려요.  # 벽   . 바닥   S 출발   G 도착
# ════════════════════════════════════════════════════════════
def patrol_v(col, row_top, row_bottom, period, phase=0.0):
    """col 열에서 위아래로 왕복하는 톱날. period = 한 번 왕복하는 걸음 수"""
    x = (col + 0.5) * TILE
    return dict(kind="patrol", a=(x, row_top * TILE + SAW_R), b=(x, (row_bottom + 1) * TILE - SAW_R),
                period=period, phase=phase)


def patrol_h(row, col_left, col_right, period, phase=0.0):
    """row 행에서 좌우로 왕복하는 톱날"""
    y = (row + 0.5) * TILE
    return dict(kind="patrol", a=(col_left * TILE + SAW_R, y), b=((col_right + 1) * TILE - SAW_R, y),
                period=period, phase=phase)


def orbit(cx, cy, radius, speed, phase=0.0):
    """(cx, cy) 칸을 중심으로 빙글빙글 도는 톱날. speed = 한 걸음에 도는 각도 (라디안)"""
    return dict(kind="orbit", c=(cx * TILE, cy * TILE), r=radius, w=speed, phase=phase)


LEVELS = [
    dict(
        name="지그재그 계곡",
        map=["#" * 28]
        + ["#SSS" + "." * 14 + "#" * 10] * 3
        + ["#" * 15 + "..." + "#" * 10] * 7
        + ["#" * 15 + "." * 9 + "GGG#"] * 3
        + ["#" * 28] * 2,
        saws=[patrol_v(7, 1, 3, 90, 0.0), patrol_v(10, 1, 3, 90, 0.33), patrol_v(13, 1, 3, 90, 0.66),
              patrol_h(6, 15, 17, 80, 0.0), patrol_h(8, 15, 17, 80, 0.5),
              patrol_v(19, 11, 13, 70, 0.0), patrol_v(21, 11, 13, 70, 0.5)],
    ),
    dict(
        name="회전 톱날 광장",
        map=["#" * 28] * 2
        + ["####" + "." * 20 + "####"] * 4
        + ["#SSS" + "." * 20 + "GGG#"] * 4
        + ["####" + "." * 20 + "####"] * 4
        + ["#" * 28] * 2,
        saws=[orbit(14, 8, r, 0.022, ph) for ph in (0.0, math.pi) for r in (45, 85, 125, 165)]
        + [orbit(14, 8, 0, 0.0), patrol_h(2, 4, 23, 220, 0.0), patrol_h(13, 4, 23, 220, 0.5)],
    ),
    dict(
        name="엇갈리는 문",
        map=["#" * 28] * 5
        + ["#SSS" + "." * 20 + "GGG#"] * 6
        + ["#" * 28] * 5,
        saws=[patrol_v(6, 5, 10, 60, 0.0), patrol_v(8, 5, 10, 80, 0.5), patrol_v(10, 5, 10, 60, 0.25),
              patrol_v(13, 5, 10, 100, 0.0), patrol_v(13, 5, 10, 100, 0.5),
              orbit(16.5, 8, 75, 0.04, 0.0), orbit(16.5, 8, 75, 0.04, math.pi),
              patrol_v(19, 5, 10, 50, 0.0), patrol_v(21, 5, 10, 50, 0.5)],
    ),
]


def saw_position(saw, t):
    """t번째 걸음에서 톱날이 있는 곳. 톱날은 항상 똑같이 움직여요."""
    if saw["kind"] == "patrol":
        u = (t / saw["period"] + saw["phase"]) % 1.0
        k = 1 - abs(2 * u - 1)                      # 0 → 1 → 0 으로 왕복
        (ax, ay), (bx, by) = saw["a"], saw["b"]
        return ax + (bx - ax) * k, ay + (by - ay) * k
    angle = saw["w"] * t + saw["phase"]
    cx, cy = saw["c"]
    return cx + saw["r"] * math.cos(angle), cy + saw["r"] * math.sin(angle)


# ════════════════════════════════════════════════════════════
# 3. 게임 세계 — 벽, 도착 지점, 톱날, 목표까지 남은 거리
# ════════════════════════════════════════════════════════════
class World:
    def __init__(self, level):
        self.name = level["name"]
        self.tiles = level["map"]
        assert len(self.tiles) == ROWS and all(len(row) == COLS for row in self.tiles), "맵 크기가 맞지 않아요"
        self.wall = np.array([[ch == "#" for ch in row] for row in self.tiles])
        self.goal = np.array([[ch == "G" for ch in row] for row in self.tiles])
        starts = [(c, r) for r, row in enumerate(self.tiles) for c, ch in enumerate(row) if ch == "S"]
        self.start = np.array([np.mean([c for c, _ in starts]) + 0.5,
                               np.mean([r for _, r in starts]) + 0.5]) * TILE
        self.saws = level["saws"]
        self.distance = self._distance_map()
        self.start_distance = float(self.distance_at(self.start[None, :])[0])

    def _distance_map(self):
        """도착 지점에서부터 물이 퍼지듯 거리를 재요 (벽을 돌아가는 실제 거리)."""
        f = TILE // FINE
        floor = np.repeat(np.repeat(~self.wall, f, 0), f, 1)
        goal = np.repeat(np.repeat(self.goal, f, 0), f, 1)
        dist = np.full(floor.shape, 10 ** 6, dtype=int)
        queue = deque()
        for y, x in zip(*np.nonzero(goal)):
            dist[y, x] = 0
            queue.append((y, x))
        while queue:
            y, x = queue.popleft()
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < dist.shape[0] and 0 <= nx < dist.shape[1] and floor[ny, nx] and dist[ny, nx] > dist[y, x] + 1:
                    dist[ny, nx] = dist[y, x] + 1
                    queue.append((ny, nx))
        return dist

    def distance_at(self, pos):
        cx = np.clip((pos[:, 0] // FINE).astype(int), 0, self.distance.shape[1] - 1)
        cy = np.clip((pos[:, 1] // FINE).astype(int), 0, self.distance.shape[0] - 1)
        return self.distance[cy, cx]

    def blocked(self, x, y):
        """점(반지름 AGENT_R)이 (x, y)에 있으면 벽에 걸리는지"""
        r = AGENT_R - 0.01
        hit = np.zeros(len(x), dtype=bool)
        for dx in (-r, r):
            for dy in (-r, r):
                ix = np.clip(((x + dx) // TILE).astype(int), 0, COLS - 1)
                iy = np.clip(((y + dy) // TILE).astype(int), 0, ROWS - 1)
                hit |= self.wall[iy, ix]
        return hit

    def in_goal(self, pos):
        ix = np.clip((pos[:, 0] // TILE).astype(int), 0, COLS - 1)
        iy = np.clip((pos[:, 1] // TILE).astype(int), 0, ROWS - 1)
        return self.goal[iy, ix]

    def saw_positions(self, t):
        return np.array([saw_position(s, t) for s in self.saws]).reshape(-1, 2)


# ════════════════════════════════════════════════════════════
# 4. 유전 알고리즘 — 점 500개의 한 세대
# ════════════════════════════════════════════════════════════
class Population:
    """각 점의 유전자 = "언제 어느 방향으로 갈지" 적힌 목록 (유전자 1개 = MOVE_HOLD 걸음)"""

    def __init__(self, world, size=POPULATION, seed=None):
        self.world = world
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.genomes = self.rng.integers(0, 9, size=(size, GENOME_LEN), dtype=np.int8)   # 처음엔 완전히 랜덤
        self.generation = 1
        self.limit = START_STEPS
        self.history = []            # 세대별 최고 기록 (목표까지 남은 거리 %)
        self.first_reach = None      # 처음 도착한 세대
        self.best_steps = None       # 지금까지 가장 빨리 도착한 걸음 수
        self.reset_run()

    def reset_run(self):
        n = self.size
        self.pos = np.tile(self.world.start, (n, 1)).astype(float)
        self.dead = np.zeros(n, dtype=bool)
        self.reached = np.zeros(n, dtype=bool)
        self.reach_step = np.zeros(n, dtype=int)
        self.t = 0
        self.trail = [tuple(self.pos[0])]     # 0번 = 지난 세대 1등(챔피언)의 발자취

    @property
    def alive(self):
        return ~(self.dead | self.reached)

    def finished(self):
        return self.t >= self.limit or not self.alive.any()

    def step(self):
        """모든 점이 유전자에 적힌 대로 한 걸음씩 움직여요."""
        alive = self.alive
        move = DIR_VECTORS[self.genomes[:, self.t // MOVE_HOLD]] * alive[:, None]
        w = self.world
        nx = self.pos[:, 0] + move[:, 0]                  # 가로 먼저 움직이고
        ok = ~w.blocked(nx, self.pos[:, 1])
        self.pos[ok, 0] = nx[ok]
        ny = self.pos[:, 1] + move[:, 1]                  # 세로로 움직여요 (벽에 미끄러지듯)
        ok = ~w.blocked(self.pos[:, 0], ny)
        self.pos[ok, 1] = ny[ok]

        saws = w.saw_positions(self.t + 1)
        if len(saws):
            d2 = ((self.pos[:, None, :] - saws[None, :, :]) ** 2).sum(axis=2)
            self.dead |= (d2 < (AGENT_R + SAW_R) ** 2).any(axis=1) & alive
        arrived = w.in_goal(self.pos) & self.alive
        self.reached |= arrived
        self.reach_step[arrived] = self.t + 1
        self.t += 1
        self.trail.append(tuple(self.pos[0]))

    def run_to_end(self):
        while not self.finished():
            self.step()

    def scores(self):
        """적합도(점수): 도착했으면 빠를수록, 못 했으면 목표에 가까울수록 높아요."""
        dist = self.world.distance_at(self.pos).astype(float)
        score = np.where(self.reached, 1000.0 + (MAX_STEPS - self.reach_step), -dist)
        score = np.where(self.dead, score - DEAD_PENALTY, score)
        return score, dist

    def evolve(self):
        """세대 교체: 선택 → 복제 → 돌연변이. 새로 도착한 기록이 있으면 True를 돌려줘요."""
        score, dist = self.scores()
        best = int(np.argmax(score))
        newly_reached = False
        if self.reached.any():
            steps = int(self.reach_step[self.reached].min())
            if self.first_reach is None:
                self.first_reach = self.generation
                newly_reached = True
            self.best_steps = steps if self.best_steps is None else min(self.best_steps, steps)
            self.history.append(0.0)
        else:
            self.history.append(100.0 * float(dist.min()) / self.world.start_distance)

        # ① 선택: 무작위로 TOURNAMENT마리를 뽑아 그중 1등을 부모로 (499번 반복)
        n = self.size
        contenders = self.rng.integers(0, n, size=(n - 1, TOURNAMENT))
        winners = contenders[np.arange(n - 1), np.argmax(score[contenders], axis=1)]
        children = self.genomes[winners].copy()               # ② 복제

        # ③ 돌연변이: 앞부분은 조금만, 새로 늘어난 뒷부분은 많이 바꿔요
        rate = np.full(GENOME_LEN, MUTATION_OLD)
        rate[max(0, self.limit - NEW_WINDOW) // MOVE_HOLD:] = MUTATION_NEW
        mask = self.rng.random(children.shape) < rate
        children[mask] = self.rng.integers(0, 9, size=int(mask.sum()), dtype=np.int8)

        # 1등(챔피언)은 그대로 살려 두고(엘리트 보존), 나머지는 자식들로
        self.genomes = np.vstack([self.genomes[best:best + 1], children])
        self.generation += 1

        # ④ 분할 정복: 아직 아무도 도착 못 했으면 몇 세대마다 걸음 수를 조금씩 늘려요
        if self.first_reach is None and self.generation % INCREASE_EVERY == 0:
            self.limit = min(MAX_STEPS, self.limit + STEP_INCREASE)
        self.reset_run()
        return newly_reached


def train_headless(level_index, max_generations=400, seed=None, quiet=False):
    """화면 없이 학습만 해요. 처음 도착할 때까지 걸린 세대 수를 돌려줘요."""
    pop = Population(World(LEVELS[level_index]), seed=seed)
    start = time.perf_counter()
    while pop.generation <= max_generations:
        pop.run_to_end()
        gen, alive_end = pop.generation, int((~pop.dead).sum())
        if pop.evolve() and not quiet:
            print(f"  ★ {gen}세대에서 첫 도착!")
        if not quiet and (gen % 10 == 0 or gen == 1):
            best = "도착" if pop.first_reach else f"남은 거리 {pop.history[-1]:.0f}%"
            print(f"  {gen:4d}세대 | 걸음 {pop.limit:4d} | 끝까지 살아남음 {alive_end:3d} | 최고 기록: {best}")
        if pop.first_reach and pop.generation - pop.first_reach >= 20:
            break
    return pop, time.perf_counter() - start


# ════════════════════════════════════════════════════════════
# 5. 화면 (tkinter)
# ════════════════════════════════════════════════════════════
class App:
    WIN_LETTERS = {66: "b", 70: "f", 82: "r"}       # 윈도우 키 코드 → 글자 (한글 입력 상태 대비)
    SPEEDS = [1, 2, 4, 8, 16]

    def __init__(self, root, level_index=0):
        self.root = root
        root.title("진화 실험실 — 톱날 피하기 (유전 알고리즘)")
        root.configure(bg=PANEL_BG)
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=CANVAS_W, height=CANVAS_H, bg=BG, highlightthickness=0)
        self.canvas.grid(row=0, column=0)
        self.build_panel()

        self.speed_i = 2
        self.fast = False
        self.paused = False
        self.champion_only = False
        self.message = None
        root.bind("<KeyPress>", self.on_key)
        self.load_level(level_index)
        root.after(100, root.focus_force)
        self.tick()

    # ── 오른쪽 패널 ───────────────────────────────
    def build_panel(self):
        p = tk.Frame(self.root, bg=PANEL_BG, padx=14, pady=12, width=270)
        p.grid(row=0, column=1, sticky="ns")
        p.pack_propagate(False)
        tk.Label(p, text="진화 실험실", font=(KFONT, 16, "bold"), fg=TEXT, bg=PANEL_BG).pack(anchor="w")
        tk.Label(p, text="유전 알고리즘으로 톱날 피하기", font=(KFONT, 9), fg=DIM, bg=PANEL_BG).pack(anchor="w")
        self.level_label = tk.Label(p, font=(KFONT, 11, "bold"), fg=AGENT_FILL, bg=PANEL_BG)
        self.level_label.pack(anchor="w", pady=(6, 2))

        stats = tk.Frame(p, bg=PANEL_BG)
        stats.pack(fill="x")
        stats.columnconfigure(1, weight=1)
        self.stats = {}
        for row, (key, label) in enumerate((("gen", "세대 Generation"), ("alive", "살아 있음 Alive"),
                                            ("reached", "도착"), ("steps", "걸음 Steps"),
                                            ("best", "최고 기록"), ("first", "첫 도착"), ("speed", "보는 속도"))):
            tk.Label(stats, text=label, font=(KFONT, 9), fg=DIM, bg=PANEL_BG, pady=0).grid(row=row, column=0, sticky="w")
            value = tk.Label(stats, text="-", font=("Consolas", 10, "bold"), fg=TEXT, bg=PANEL_BG, pady=0,
                             width=14, anchor="e")
            value.grid(row=row, column=1, sticky="e")
            self.stats[key] = value

        tk.Label(p, text="세대별 최고 기록 (목표까지 남은 거리)", font=(KFONT, 8), fg=DIM, bg=PANEL_BG).pack(anchor="w", pady=(8, 2))
        self.chart = tk.Canvas(p, width=240, height=72, bg="#0e1324", highlightthickness=0)
        self.chart.pack(anchor="w")

        keys = tk.Frame(p, bg=PANEL_BG)
        keys.pack(side="bottom", fill="x")
        for row, (key, action) in enumerate((("Space", "일시정지"), ("↑ ↓ · F", "보는 속도 · 빠른 진화"),
                                             ("B", "챔피언(지난 세대 1등)만 보기"), ("1 2 3 · R", "레벨 · 처음부터"),
                                             ("Esc", "종료"))):
            tk.Label(keys, text=key, font=(KFONT, 9, "bold"), fg="#b8c0dc", bg=PANEL_BG).grid(row=row, column=0, sticky="w")
            tk.Label(keys, text=action, font=(KFONT, 9), fg=DIM, bg=PANEL_BG).grid(row=row, column=1, sticky="w", padx=10)

    # ── 레벨 불러오기 ─────────────────────────────
    def load_level(self, index):
        self.level_index = index
        self.world = World(LEVELS[index])
        self.pop = Population(self.world)
        self.message = None
        self.level_label.config(text=f"레벨 {index + 1} · {self.world.name}")
        self.draw_static()

    def draw_static(self):
        c, w = self.canvas, self.world
        c.delete("all")
        for r, row in enumerate(w.tiles):
            for col, ch in enumerate(row):
                if ch == "#":
                    continue
                fill, line = {"S": (START_FILL, START_LINE), "G": (GOAL_FILL, GOAL_LINE)}.get(ch, (FLOOR, FLOOR_LINE))
                c.create_rectangle(col * TILE, r * TILE, (col + 1) * TILE, (r + 1) * TILE, fill=fill, outline=line)
        for ch, text, color in (("S", "START", START_LINE), ("G", "GOAL", GOAL_LINE)):
            cells = [(col, r) for r, row in enumerate(w.tiles) for col, x in enumerate(row) if x == ch]
            cx = (np.mean([a for a, _ in cells]) + 0.5) * TILE
            top = min(b for _, b in cells) * TILE
            c.create_text(cx, top + 10, text=text, fill=color, font=("Consolas", 9, "bold"))
        for s in w.saws:                                   # 톱날이 다니는 길 (흐리게)
            if s["kind"] == "patrol":
                c.create_line(*s["a"], *s["b"], fill=SAW_PATH, width=2, dash=(4, 4))
            elif s["r"] > 0:
                (cx, cy), r = s["c"], s["r"]
                c.create_oval(cx - r, cy - r, cx + r, cy + r, outline=SAW_PATH, dash=(4, 4))

        self.trail_item = c.create_line(0, 0, 0, 0, fill="#ffffff", width=1, dash=(2, 3))
        self.agent_items = [c.create_oval(-20, -20, -10, -10, fill=AGENT_FILL, outline="") for _ in range(self.pop.size)]
        self.shown = np.zeros(self.pop.size, dtype=bool)    # 지금 화면에 보이는 점
        self.gold = np.zeros(self.pop.size, dtype=bool)     # 금색(도착)으로 칠한 점
        self.champ_item = c.create_oval(-20, -20, -10, -10, fill=CHAMP_FILL, outline="#000000", width=2)
        self.saw_items = [(c.create_oval(0, 0, 0, 0, fill=SAW_FILL, outline=SAW_EDGE, width=2),
                           c.create_line(0, 0, 0, 0, fill="#7a2410", width=2),
                           c.create_line(0, 0, 0, 0, fill="#7a2410", width=2)) for _ in w.saws]
        self.fast_text = c.create_text(CANVAS_W / 2, CANVAS_H / 2, text="", fill=TEXT, font=(KFONT, 18, "bold"))
        self.msg_box = c.create_rectangle(0, 0, 0, 0, fill="#000000", outline=GOAL_LINE, width=2, state="hidden")
        self.msg_text = c.create_text(CANVAS_W / 2, 24, text="", fill=GOAL_LINE, font=(KFONT, 13, "bold"),
                                      anchor="n", justify="center")

    # ── 키보드 ────────────────────────────────────
    def on_key(self, event):
        key = event.keysym
        if sys.platform == "win32" and event.keycode in self.WIN_LETTERS:
            key = self.WIN_LETTERS[event.keycode]
        elif len(key) == 1:
            key = key.lower()
        if key == "Escape":
            self.root.destroy()
        elif key == "space":
            self.paused = not self.paused
        elif key == "Up":
            self.speed_i = min(len(self.SPEEDS) - 1, self.speed_i + 1)
        elif key == "Down":
            self.speed_i = max(0, self.speed_i - 1)
        elif key == "f":
            self.fast = not self.fast
        elif key == "b":
            self.champion_only = not self.champion_only
        elif key in ("1", "2", "3") and int(key) <= len(LEVELS):
            self.load_level(int(key) - 1)
        elif key == "r":
            self.load_level(self.level_index)

    # ── 게임 루프 ─────────────────────────────────
    def tick(self):
        if not self.paused:
            steps = 400 if self.fast else self.SPEEDS[self.speed_i]
            for _ in range(steps):
                if self.pop.finished():
                    self.end_generation()
                    if not self.fast:
                        break
                self.pop.step()
        self.draw()
        self.update_panel()
        self.root.after(16, self.tick)

    def end_generation(self):
        if self.pop.evolve():
            self.message = (f"첫 도착! {self.pop.first_reach}세대 만에 목표에 닿았어요\n"
                            f"이제부터는 더 빨리 가는 길을 찾아 진화해요", time.perf_counter() + 5)
            self.fast = False

    # ── 그리기 ────────────────────────────────────
    def draw(self):
        c, pop = self.canvas, self.pop
        t = pop.t
        for (body, l1, l2), s in zip(self.saw_items, self.world.saws):
            x, y = saw_position(s, t)
            a = t * 0.3
            dx, dy = SAW_R * math.cos(a), SAW_R * math.sin(a)
            c.coords(body, x - SAW_R, y - SAW_R, x + SAW_R, y + SAW_R)
            c.coords(l1, x - dx, y - dy, x + dx, y + dy)
            c.coords(l2, x + dy, y - dx, x - dy, y + dx)

        # 점 500개: 바뀐 것만 다시 그려야 화면이 버벅이지 않아요
        visible = ~pop.dead & (not (self.fast or self.champion_only))
        visible[0] = False                                   # 0번(챔피언)은 따로 하얗게 그려요
        for i in np.nonzero(self.shown & ~visible)[0]:
            c.coords(self.agent_items[i], -20, -20, -10, -10)
        for i in np.nonzero(pop.reached != self.gold)[0]:
            c.itemconfigure(self.agent_items[i], fill=REACHED_FILL if pop.reached[i] else AGENT_FILL)
        self.gold = pop.reached.copy()
        for i in np.nonzero(visible & (pop.alive | ~self.shown))[0]:
            x, y = pop.pos[i]
            c.coords(self.agent_items[i], x - AGENT_R, y - AGENT_R, x + AGENT_R, y + AGENT_R)
        self.shown = visible
        x, y = pop.pos[0]
        r = AGENT_R + 1
        if self.fast or (pop.dead[0] and not self.champion_only):
            c.coords(self.champ_item, -20, -20, -10, -10)
        else:
            c.coords(self.champ_item, x - r, y - r, x + r, y + r)
        if len(pop.trail) > 1 and not self.fast:
            c.coords(self.trail_item, *[v for p in pop.trail for v in p])
        else:
            c.coords(self.trail_item, 0, 0, 0, 0)
        c.itemconfigure(self.fast_text, text="빠른 진화 중 ▶▶\nF를 누르면 다시 보여 줘요" if self.fast else "")

        if self.message and time.perf_counter() < self.message[1]:
            c.itemconfigure(self.msg_text, text=self.message[0])
            x1, y1, x2, y2 = c.bbox(self.msg_text)
            c.coords(self.msg_box, x1 - 12, y1 - 8, x2 + 12, y2 + 8)
            c.itemconfigure(self.msg_box, state="normal")
            c.tag_raise(self.msg_box)
            c.tag_raise(self.msg_text)
        else:
            c.itemconfigure(self.msg_text, text="")
            c.itemconfigure(self.msg_box, state="hidden")

    def update_panel(self):
        pop, s = self.pop, self.stats
        s["gen"].config(text=str(pop.generation))
        s["alive"].config(text=f"{int(pop.alive.sum())} / {pop.size}")
        s["reached"].config(text=str(int(pop.reached.sum())))
        s["steps"].config(text=f"{pop.t} / {pop.limit}")
        if pop.best_steps:
            s["best"].config(text=f"{pop.best_steps}걸음 도착", fg=REACHED_FILL)
        elif pop.history:
            s["best"].config(text=f"남은 거리 {pop.history[-1]:.0f}%", fg=TEXT)
        else:
            s["best"].config(text="-", fg=TEXT)
        s["first"].config(text=f"{pop.first_reach}세대" if pop.first_reach else "아직")
        s["speed"].config(text="빠른 진화" if self.fast else ("일시정지" if self.paused else f"×{self.SPEEDS[self.speed_i]}"))
        self.draw_chart()

    def draw_chart(self):
        ch, hist = self.chart, self.pop.history
        ch.delete("all")
        w, h, pad = 240, 72, 6
        ch.create_line(pad, pad, pad, h - pad, fill="#2a3358")
        ch.create_line(pad, h - pad, w - pad, h - pad, fill="#2a3358")
        ch.create_text(pad + 3, pad, text="100%", anchor="nw", fill=DIM, font=("Consolas", 7))
        ch.create_text(pad + 3, h - pad - 1, text="0% = 도착", anchor="sw", fill=DIM, font=(KFONT, 7))
        if len(hist) < 2:
            return
        n = max(len(hist), 20)
        pts = []
        for i, v in enumerate(hist):
            pts += [pad + (w - 2 * pad) * i / (n - 1), h - pad - (h - 2 * pad) * min(v, 100) / 100]
        ch.create_line(*pts, fill=AGENT_FILL, width=2)
        if self.pop.first_reach:
            x = pad + (w - 2 * pad) * (self.pop.first_reach - 1) / (n - 1)
            ch.create_line(x, pad, x, h - pad, fill=REACHED_FILL, dash=(3, 3))
            left = x > w / 2
            ch.create_text(x - 3 if left else x + 3, pad + 8, text=f"{self.pop.first_reach}세대 첫 도착",
                           anchor="e" if left else "w", fill=REACHED_FILL, font=(KFONT, 7))


def main():
    args = sys.argv[1:]
    if "--train" in args:
        level = int(args[args.index("--train") + 1]) - 1
        print(f"레벨 {level + 1} · {LEVELS[level]['name']} 학습 시작 (점 {POPULATION}개)")
        pop, sec = train_headless(level)
        if pop.first_reach:
            print(f"완료: {pop.first_reach}세대에 첫 도착, 최고 기록 {pop.best_steps}걸음 ({sec:.1f}초)")
        else:
            print(f"아직 도착 못 했어요: 최고 기록 남은 거리 {pop.history[-1]:.0f}% ({sec:.1f}초)")
        return
    level = int(args[args.index("--level") + 1]) - 1 if "--level" in args else 0
    root = tk.Tk()
    App(root, level)
    root.mainloop()


if __name__ == "__main__":
    main()

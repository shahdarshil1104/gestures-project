"""
Gesture-Controlled Particle System (Minimal Apple-Style UI)
-----------------------------------------------------------

Visual Style:
    - Soft gradient background (light, pastel)
    - Glowing particles with smooth motion
    - Glassmorphism-style info panel (translucent rounded rect)
    - Clean, modern look suitable for demos / LinkedIn posts

Gestures:
    - OPEN HAND  : Particles spread out from the center.
    - FIST       : Particles cluster toward the center.
    - PINCH      : Grab and drag the nearest particle.
    - SWIPE      : Strong hand movement pushes all particles in that direction.

Tech stack:
    - Python
    - MediaPipe (hand tracking)
    - OpenCV (webcam)
    - Pygame (visualization)

Run:
    python gesture_particles_pretty.py
"""

import cv2
import math
import sys
from collections import deque
from typing import List, Tuple, Optional

import mediapipe as mp
import pygame

# ==============================
# Global Settings
# ==============================

WIDTH, HEIGHT = 960, 720
FPS = 30
NUM_PARTICLES = 40

# Gesture thresholds (tweak as needed)
PINCH_THRESHOLD_NORM = 0.05      # Thumb–index distance (normalized)
SWIPE_MIN_DIST_PIXELS = 120      # Total wrist movement over history
SWIPE_HISTORY_FRAMES = 6         # Frames to consider for swipe
SMALL_MOVE_MAX_PIXELS = 80       # Below this = "normal movement" (controls center)

# Spread behavior
CLUSTER_FACTOR = 0.90            # When fist: multiply distance to center
SPREAD_FACTOR = 1.02             # When open: multiply distance to center
MAX_DISTANCE_FROM_CENTER = 350   # Limit spread


# ==============================
# Utility Functions
# ==============================

def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation."""
    return a + (b - a) * t


def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))


# ==============================
# Particle Class (with Glow)
# ==============================

class Particle:
    def __init__(self, x: float, y: float, radius: int = 10):
        self.x = x
        self.y = y
        self.radius = radius
        self.vx = 0.0
        self.vy = 0.0

        # Base visual style: light blue/white-ish
        self.base_color = (220, 235, 255)  # core circle
        self.glow_color = (180, 210, 255, 60)  # RGBA for glow

        # Pre-render glow & core surfaces (for performance & nicer visuals)
        self._create_surfaces()

    def _create_surfaces(self):
        size = self.radius * 4
        self.glow_surface = pygame.Surface((size, size), pygame.SRCALPHA)
        self.core_surface = pygame.Surface((size, size), pygame.SRCALPHA)

        center = (size // 2, size // 2)

        # Glow: bigger, transparent circle
        pygame.draw.circle(
            self.glow_surface,
            self.glow_color,
            center,
            self.radius * 2,
        )

        # Core: solid circle
        pygame.draw.circle(
            self.core_surface,
            self.base_color,
            center,
            self.radius,
        )

        self.surface_offset = (size // 2, size // 2)

    def apply_impulse(self, ix: float, iy: float):
        self.vx += ix
        self.vy += iy

    def update(self):
        # Simple friction so things settle a bit
        friction = 0.90
        self.vx *= friction
        self.vy *= friction

        self.x += self.vx
        self.y += self.vy

        # Bounce off edges (soft)
        if self.x - self.radius < 0:
            self.x = self.radius
            self.vx *= -0.5
        elif self.x + self.radius > WIDTH:
            self.x = WIDTH - self.radius
            self.vx *= -0.5

        if self.y - self.radius < 0:
            self.y = self.radius
            self.vy *= -0.5
        elif self.y + self.radius > HEIGHT:
            self.y = HEIGHT - self.radius
            self.vy *= -0.5

    def move_relative_to_center(self, cx: float, cy: float, factor: float):
        dx = self.x - cx
        dy = self.y - cy
        dist = math.hypot(dx, dy)

        if dist > 1e-5:
            # Limit max distance to avoid flying away forever
            new_dist = clamp(dist * factor, 10, MAX_DISTANCE_FROM_CENTER)
            scale = new_dist / dist
            self.x = cx + dx * scale
            self.y = cy + dy * scale

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def draw(self, surface: pygame.Surface, highlight: bool = False):
        # Draw glow + core using pre-rendered surfaces
        gx = int(self.x - self.surface_offset[0])
        gy = int(self.y - self.surface_offset[1])

        surface.blit(self.glow_surface, (gx, gy))
        surface.blit(self.core_surface, (gx, gy))

        # If grabbed, draw a subtle highlight ring
        if highlight:
            pygame.draw.circle(
                surface,
                (120, 200, 255),
                (int(self.x), int(self.y)),
                self.radius + 3,
                width=2,
            )


# ==============================
# Hand + Gesture Helper
# ==============================

class HandGestureTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.wrist_history = deque(maxlen=SWIPE_HISTORY_FRAMES)

    def process(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            self.wrist_history.clear()
            return None
        return result.multi_hand_landmarks[0]  # single hand

    def detect_gestures(self, hand_landmarks):
        """Return dict with:
        {
            'gesture': str,
            'is_fist': bool,
            'is_open_hand': bool,
            'is_pinch': bool,
            'wrist_px': (x, y),
            'center_motion': (dx, dy),
            'swipe_vector': (ix, iy) or None
        }
        """
        lm = hand_landmarks.landmark

        # Wrist position (normalized and pixel)
        wrist = lm[0]
        wrist_px = (int(wrist.x * WIDTH), int(wrist.y * HEIGHT))

        # ---- Determine finger states (extended / curled) ----
        tip_ids = [4, 8, 12, 16, 20]
        extended_count = 0

        for tip_id in tip_ids:
            tip_y = lm[tip_id].y
            pip_y = lm[tip_id - 2].y  # joint below tip
            # Tip above pip → finger extended (in image coords: smaller y is "up")
            if tip_y < pip_y:
                extended_count += 1

        is_fist = extended_count <= 1
        is_open_hand = extended_count >= 4

        # ---- Pinch detection (thumb + index) ----
        thumb_tip = lm[4]
        index_tip = lm[8]
        pinch_dist = math.hypot(
            thumb_tip.x - index_tip.x,
            thumb_tip.y - index_tip.y,
        )
        is_pinch = pinch_dist < PINCH_THRESHOLD_NORM

        # ---- Wrist movement history for swipe + subtle motion ----
        swipe_vector = None
        center_dx, center_dy = 0.0, 0.0

        self.wrist_history.append(wrist_px)
        if len(self.wrist_history) >= 2:
            dx = self.wrist_history[-1][0] - self.wrist_history[-2][0]
            dy = self.wrist_history[-1][1] - self.wrist_history[-2][1]

            # Small movement → gently move center
            if math.hypot(dx, dy) < SMALL_MOVE_MAX_PIXELS:
                center_dx = dx
                center_dy = dy

        # Swipe detection using total movement across history
        if len(self.wrist_history) >= 2:
            total_dx = self.wrist_history[-1][0] - self.wrist_history[0][0]
            total_dy = self.wrist_history[-1][1] - self.wrist_history[0][1]
            total_dist = math.hypot(total_dx, total_dy)

            if total_dist > SWIPE_MIN_DIST_PIXELS and not is_fist:
                # Swipe impulse vector (normalized then scaled)
                mag = max(total_dist, 1.0)
                swipe_vector = (total_dx / mag * 15.0, total_dy / mag * 15.0)
                # Reset history to avoid repeated swipes from same movement
                self.wrist_history.clear()

        # ---- Decide final gesture label (for UI) ----
        if is_pinch:
            gesture_name = "PINCH (grab / drag)"
        elif swipe_vector is not None:
            gesture_name = "SWIPE"
        elif is_fist:
            gesture_name = "FIST (cluster)"
        elif is_open_hand:
            gesture_name = "OPEN (spread)"
        else:
            gesture_name = "NEUTRAL"

        return {
            "gesture": gesture_name,
            "is_fist": is_fist,
            "is_open_hand": is_open_hand,
            "is_pinch": is_pinch,
            "wrist_px": wrist_px,
            "center_motion": (center_dx, center_dy),
            "swipe_vector": swipe_vector,
        }


# ==============================
# Main App
# ==============================

class GestureParticleApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Gesture-Controlled Particle System")

        self.clock = pygame.time.Clock()

        # Fonts
        self.title_font = pygame.font.SysFont("SF Pro Display", 26, bold=True)
        self.body_font = pygame.font.SysFont("SF Pro Text", 20)
        self.small_font = pygame.font.SysFont("SF Pro Text", 16)

        self.center_x = WIDTH // 2
        self.center_y = HEIGHT // 2

        # Create particles
        self.particles: List[Particle] = []
        self._create_particles()

        self.gesture_tracker = HandGestureTracker()
        self.grabbed_particle: Optional[Particle] = None

        # Background gradient (pre-rendered)
        self.bg_surface = self._create_gradient_background()

        # Webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Could not open webcam.")
            sys.exit(1)

    def _create_particles(self):
        import random
        for _ in range(NUM_PARTICLES):
            angle = random.uniform(0, 2 * math.pi)
            radius = random.uniform(40, 160)
            x = self.center_x + math.cos(angle) * radius
            y = self.center_y + math.sin(angle) * radius
            p = Particle(x, y, radius=random.randint(7, 12))
            self.particles.append(p)

    def _create_gradient_background(self) -> pygame.Surface:
        """Create a soft vertical gradient background in Apple-style pastel tones."""
        bg = pygame.Surface((WIDTH, HEIGHT))
        for y in range(HEIGHT):
            t = y / HEIGHT
            # From very light bluish at top → slightly warmer at bottom
            r = int(lerp(238, 224, t))
            g = int(lerp(244, 230, t))
            b = int(lerp(252, 239, t))
            pygame.draw.line(bg, (r, g, b), (0, y), (WIDTH, y))
        return bg

    def find_nearest_particle(self, x: float, y: float) -> Particle:
        return min(self.particles, key=lambda p: p.distance_to(x, y))

    def update_particles(self, gesture_info):
        is_fist = gesture_info["is_fist"]
        is_open_hand = gesture_info["is_open_hand"]
        is_pinch = gesture_info["is_pinch"]
        swipe_vec = gesture_info["swipe_vector"]
        wrist_px = gesture_info["wrist_px"]

        # Move center with small hand motion
        center_dx, center_dy = gesture_info["center_motion"]
        self.center_x = clamp(self.center_x + center_dx * 0.3, 0, WIDTH)
        self.center_y = clamp(self.center_y + center_dy * 0.3, 0, HEIGHT)

        # Cluster / spread behavior
        if is_fist:
            factor = CLUSTER_FACTOR
        elif is_open_hand:
            factor = SPREAD_FACTOR
        else:
            factor = 1.0

        if factor != 1.0:
            for p in self.particles:
                p.move_relative_to_center(self.center_x, self.center_y, factor)

        # Swipe impulse
        if swipe_vec is not None:
            ix, iy = swipe_vec
            for p in self.particles:
                p.apply_impulse(ix, iy)

        # Pinch grab / drag
        if is_pinch:
            if self.grabbed_particle is None:
                self.grabbed_particle = self.find_nearest_particle(*wrist_px)
            # Drag: snap towards wrist position with smoothing
            gx = lerp(self.grabbed_particle.x, wrist_px[0], 0.4)
            gy = lerp(self.grabbed_particle.y, wrist_px[1], 0.4)
            self.grabbed_particle.x = gx
            self.grabbed_particle.y = gy
            self.grabbed_particle.vx = 0
            self.grabbed_particle.vy = 0
        else:
            self.grabbed_particle = None

        # Update all particles physics
        for p in self.particles:
            p.update()

    def _draw_center_glow(self):
        """Draw a subtle glow at the system's center."""
        glow_surface = pygame.Surface((200, 200), pygame.SRCALPHA)
        center = (100, 100)
        pygame.draw.circle(glow_surface, (255, 255, 255, 40), center, 80)
        pygame.draw.circle(glow_surface, (210, 230, 255, 120), center, 30)
        x = int(self.center_x - 100)
        y = int(self.center_y - 100)
        self.screen.blit(glow_surface, (x, y))
        # Small core point
        pygame.draw.circle(
            self.screen,
            (200, 220, 255),
            (int(self.center_x), int(self.center_y)),
            4,
        )

    def _draw_glass_panel(self, gesture_name: str):
        """Glassmorphism info panel at top-left."""
        panel_width = 380
        panel_height = 110
        panel_rect = pygame.Rect(24, 24, panel_width, panel_height)

        panel_surface = pygame.Surface(panel_rect.size, pygame.SRCALPHA)

        # Slight translucent white with blur-like effect
        pygame.draw.rect(
            panel_surface,
            (255, 255, 255, 90),
            panel_surface.get_rect(),
            border_radius=24,
        )

        # Soft border
        pygame.draw.rect(
            panel_surface,
            (255, 255, 255, 160),
            panel_surface.get_rect(),
            width=1,
            border_radius=24,
        )

        # Text content
        title_text = self.title_font.render(
            "Gesture-Controlled Particles", True, (40, 60, 85)
        )
        gesture_text = self.body_font.render(
            f"Gesture: {gesture_name}", True, (60, 80, 110)
        )
        hint_text = self.small_font.render(
            "Open: spread  •  Fist: cluster  •  Pinch: drag  •  Swipe: push",
            True,
            (90, 110, 140),
        )

        panel_surface.blit(title_text, (20, 14))
        panel_surface.blit(gesture_text, (20, 46))
        panel_surface.blit(hint_text, (20, 76))

        self.screen.blit(panel_surface, panel_rect.topleft)

    def draw(self, gesture_name: str):
        # Background
        self.screen.blit(self.bg_surface, (0, 0))

        # Center glow
        self._draw_center_glow()

        # Light "connection" lines between nearby particles for a soft network effect
        max_line_dist = 140
        line_color = (190, 205, 235)
        for i in range(len(self.particles)):
            for j in range(i + 1, len(self.particles)):
                p1 = self.particles[i]
                p2 = self.particles[j]
                dist = p1.distance_to(p2.x, p2.y)
                if dist < max_line_dist:
                    alpha_factor = 1 - (dist / max_line_dist)
                    # We approximate alpha with lighter color; looks subtle on gradient
                    c = int(lerp(220, 190, alpha_factor))
                    pygame.draw.line(
                        self.screen,
                        (c, c + 5, c + 15),
                        (p1.x, p1.y),
                        (p2.x, p2.y),
                        1,
                    )

        # Draw particles
        for p in self.particles:
            highlight = (p is self.grabbed_particle)
            p.draw(self.screen, highlight=highlight)

        # Glass info panel
        self._draw_glass_panel(gesture_name)

        pygame.display.flip()

    def run(self):
        gesture_name = "No Hand Detected"

        while True:
            # ---- Handle Pygame events ----
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.cap.release()
                    pygame.quit()
                    sys.exit(0)
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.cap.release()
                    pygame.quit()
                    sys.exit(0)

            # ---- Read frame from webcam ----
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Cannot read frame from webcam.")
                break

            # Mirror image so it matches your movement
            frame = cv2.flip(frame, 1)

            # ---- Hand & gesture detection ----
            hand_landmarks = self.gesture_tracker.process(frame)

            if hand_landmarks is not None:
                gesture_info = self.gesture_tracker.detect_gestures(hand_landmarks)
                gesture_name = gesture_info["gesture"]
                self.update_particles(gesture_info)
            else:
                gesture_name = "No Hand Detected"

            # ---- Draw everything ----
            self.draw(gesture_name)

            self.clock.tick(FPS)


# ==============================
# Entry Point
# ==============================

if __name__ == "__main__":
    app = GestureParticleApp()
    app.run()
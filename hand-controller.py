import cv2
import mediapipe as mp
import numpy as np
import math
import time
import os

# =========================================================
# MODEL & CONFIG
# =========================================================

MODEL_PATH = "hand_landmarker.task"
CAMERA_INDEX = 0
FRAME_WIDTH = 1480
FRAME_HEIGHT = 780
MAX_HANDS = 2
PINCH_START_DISTANCE = 38
PINCH_RELEASE_DISTANCE = 58
PINCH_HIT_PADDING = 28
THREED_DEPTH_RATIO = 0.42
ROTATION_SENSITIVITY_X = 0.012
ROTATION_SENSITIVITY_Y = 0.010
FIST_HIT_PADDING = 32
CONTACT_DISTANCE = 60

# ---- Shape-picker button & popup menu ------------------------------------
BUTTON_RADIUS = 42
MENU_ITEM_RADIUS = 38
MENU_ITEM_SPACING = 118
MENU_Y_OFFSET = 150
UI_HIT_PADDING = 26
CLICK_FLASH_FRAMES = 10

SHAPE_MENU_ITEMS = [
    {"type": "cuboid",  "label": "CUBOID"},
    {"type": "cube",    "label": "CUBE"},
    {"type": "pyramid", "label": "PYRAMID"},
    {"type": "sphere",  "label": "SPHERE"},
]

# =========================================================
# MEDIAPIPE SETUP
# =========================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"\nModel not found:\n{MODEL_PATH}\n\n"
        "Please put hand_landmarker.task next to this Python file."
    )

# =========================================================
# HAND LANDMARK INDEX
# =========================================================

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
INDEX_PIP = 6
MIDDLE_PIP = 10
RING_PIP = 14
PINKY_PIP = 18

# =========================================================
# COLORS
# =========================================================

BLUE = (255, 170, 30)
LIGHT_BLUE = (255, 230, 130)
GLOW_BLUE = (255, 100, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
PURPLE = (255, 0, 255)
ORANGE = (0, 165, 255)

# =========================================================
# UTILITY FUNCTIONS
# =========================================================

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def midpoint(p1, p2):
    return (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))

def rotate_point(point, center, angle):
    x, y = point
    cx, cy = center
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    nx = cos_a * (x - cx) - sin_a * (y - cy) + cx
    ny = sin_a * (x - cx) + cos_a * (y - cy) + cy
    return int(nx), int(ny)

def polygon_center(points):
    if not points:
        return 0, 0
    x = sum(p[0] for p in points) / len(points)
    y = sum(p[1] for p in points) / len(points)
    return int(x), int(y)

def get_shape_points(shape):
    if hasattr(shape, "get_points"):
        return shape.get_points()
    elif hasattr(shape, "contacts"):
        return shape.contacts
    return []

def landmarks_to_points(hand_landmarks, width, height):
    points = []
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))
    return points

# =========================================================
# FINGER STATE FUNCTIONS
# =========================================================

def finger_is_open(points, tip, pip):
    wrist = points[WRIST]
    tip_distance = distance(points[tip], wrist)
    pip_distance = distance(points[pip], wrist)
    return tip_distance > pip_distance * 1.15

def is_index_open(points):
    return finger_is_open(points, INDEX_TIP, INDEX_PIP)

def is_middle_open(points):
    return finger_is_open(points, MIDDLE_TIP, MIDDLE_PIP)

def is_ring_open(points):
    return finger_is_open(points, RING_TIP, RING_PIP)

def is_pinky_open(points):
    return finger_is_open(points, PINKY_TIP, PINKY_PIP)

def is_other_fingers_closed(points):
    return (
        not is_middle_open(points)
        and not is_ring_open(points)
        and not is_pinky_open(points)
    )

def is_other_fingers_open(points):
    return (
        is_middle_open(points)
        or is_ring_open(points)
        or is_pinky_open(points)
    )

def is_only_index_open(points):
    try:
        return is_index_open(points) and is_other_fingers_closed(points)
    except:
        return False

def is_open_hand(points):
    fingers = [
        is_index_open(points),
        is_middle_open(points),
        is_ring_open(points),
        is_pinky_open(points)
    ]
    return sum(fingers) >= 3

def is_fist(points):
    try:
        return (
            not is_index_open(points)
            and not is_middle_open(points)
            and not is_ring_open(points)
            and not is_pinky_open(points)
        )
    except:
        return False

def is_strong_fist(points):
    try:
        closed = (
            not is_index_open(points)
            and not is_middle_open(points)
            and not is_ring_open(points)
            and not is_pinky_open(points)
        )
        palm_size = max(distance(points[WRIST], points[5]), 1.0)
        fingertip_distance = sum(
            distance(points[t], points[WRIST])
            for t in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
        ) / 4.0
        return closed and fingertip_distance < palm_size * 2.55
    except:
        return False

# =========================================================
# PINCH GESTURE FUNCTIONS
# =========================================================

def pinch_distance(hand_points):
    try:
        return distance(hand_points[THUMB_TIP], hand_points[INDEX_TIP])
    except:
        return float("inf")

def is_pinch_gesture(hand_points, threshold=PINCH_START_DISTANCE):
    return pinch_distance(hand_points) <= threshold

def is_pinch_gesture_hysteresis(hand_points, was_pinching):
    d = pinch_distance(hand_points)
    if was_pinching:
        return d <= PINCH_RELEASE_DISTANCE
    return d <= PINCH_START_DISTANCE

def get_pinch_point(hand_points):
    try:
        return midpoint(hand_points[THUMB_TIP], hand_points[INDEX_TIP])
    except:
        return (0, 0)

# =========================================================
# TWO HAND GESTURES
# =========================================================

def detect_index_contact(hand1, hand2):
    return distance(hand1[INDEX_TIP], hand2[INDEX_TIP]) <= CONTACT_DISTANCE

def detect_thumb_contact(hand1, hand2):
    return distance(hand1[THUMB_TIP], hand2[THUMB_TIP]) <= CONTACT_DISTANCE

# =========================================================
# GLASS SHAPE CLASS
# =========================================================

class GlassShape:
    def __init__(self, contacts):
        self.contacts = contacts
        self.center = polygon_center(contacts)
        self.scale = 1.0
        self.rotation = 0.0
        self.selected = False
        self.created_at = time.time()
        self.drag_offset = (0, 0)

    def update_contacts(self, contacts):
        if not contacts:
            return
        self.contacts = contacts
        self.center = polygon_center(contacts)

    def move(self, dx, dy):
        self.center = (self.center[0] + dx, self.center[1] + dy)
        self.contacts = [(c[0] + dx, c[1] + dy) for c in self.contacts]

    def move_to(self, target_point):
        if hasattr(self, 'drag_offset'):
            new_center = (target_point[0] - self.drag_offset[0], 
                         target_point[1] - self.drag_offset[1])
            dx = new_center[0] - self.center[0]
            dy = new_center[1] - self.center[1]
            self.move(dx, dy)

    def set_drag_offset(self, pinch_point):
        self.drag_offset = (pinch_point[0] - self.center[0],
                           pinch_point[1] - self.center[1])

    def resize(self, amount):
        self.scale *= amount
        self.scale = max(0.25, min(self.scale, 5.0))

    def rotate(self, angle):
        self.rotation += angle

    def get_vertices(self):
        count = len(self.contacts)
        if count == 0:
            return []
        
        cx, cy = self.center
        
        if count == 2:
            p1, p2 = self.contacts[0], self.contacts[1]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = max(math.hypot(dx, dy), 1)
            nx, ny = -dy / length, dx / length
            width = 35 * self.scale
            
            vertices = [
                (int(p1[0] + nx * width), int(p1[1] + ny * width)),
                (int(p2[0] + nx * width), int(p2[1] + ny * width)),
                (int(p2[0] - nx * width), int(p2[1] - ny * width)),
                (int(p1[0] - nx * width), int(p1[1] - ny * width))
            ]
        else:
            vertices = [
                (int(cx + (p[0] - cx) * self.scale), int(cy + (p[1] - cy) * self.scale))
                for p in self.contacts
            ]
        
        return [rotate_point(p, self.center, self.rotation) for p in vertices]

    def contains(self, point):
        vertices = self.get_vertices()
        if len(vertices) < 3:
            return False
        polygon = np.array(vertices, dtype=np.int32)
        return cv2.pointPolygonTest(polygon, point, False) >= 0

# =========================================================
# UV-SPHERE GEOMETRY GENERATOR
# =========================================================

def generate_uv_sphere(radius, n_lat=5, n_lon=8):
    vertices = []
    faces = []
    edges = []

    top_index = 0
    vertices.append((0.0, -radius, 0.0))

    ring_indices = []
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        y = -radius * math.cos(theta)
        r = radius * math.sin(theta)
        ring = []
        for j in range(n_lon):
            phi = 2 * math.pi * j / n_lon
            x = r * math.cos(phi)
            z = r * math.sin(phi)
            ring.append(len(vertices))
            vertices.append((x, y, z))
        ring_indices.append(ring)

    bottom_index = len(vertices)
    vertices.append((0.0, radius, 0.0))

    first_ring = ring_indices[0]
    for j in range(n_lon):
        a = first_ring[j]
        b = first_ring[(j + 1) % n_lon]
        faces.append((top_index, a, b))
        edges.append((a, b))
        if j % 2 == 0:
            edges.append((top_index, a))

    for r in range(len(ring_indices) - 1):
        ring_a = ring_indices[r]
        ring_b = ring_indices[r + 1]
        for j in range(n_lon):
            a0, a1 = ring_a[j], ring_a[(j + 1) % n_lon]
            b0, b1 = ring_b[j], ring_b[(j + 1) % n_lon]
            faces.append((a0, a1, b1, b0))
            edges.append((a0, a1))
            edges.append((a0, b0))

    last_ring = ring_indices[-1]
    for j in range(n_lon):
        a = last_ring[j]
        b = last_ring[(j + 1) % n_lon]
        faces.append((bottom_index, b, a))
        edges.append((a, b))
        if j % 2 == 0:
            edges.append((bottom_index, a))

    return vertices, faces, edges

# =========================================================
# GENERIC 3D SHAPE CLASS
# =========================================================

class ThreeDQuadrilateral:

    def __init__(self, points, shape_type="cuboid"):
        if len(points) != 4:
            raise ValueError("ThreeDQuadrilateral requires 4 points.")

        self.shape_type = shape_type if shape_type in (
            "cuboid", "cube", "pyramid", "sphere"
        ) else "cuboid"

        self.center = polygon_center(points)

        side_lengths = [
            distance(points[i], points[(i + 1) % 4])
            for i in range(4)
        ]
        self.avg_side = max(30.0, float(np.mean(side_lengths)))
        self.depth = max(40.0, self.avg_side * THREED_DEPTH_RATIO)

        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.scale = 1.0

        self.selected = False
        self.previous_rotation_point = None
        self.drag_offset = (0, 0)

        self._build_local_geometry(points)

    def _build_local_geometry(self, points):
        cx, cy = self.center
        rel = [(px - cx, py - cy) for px, py in points]
        st = self.shape_type

        if st == "cube":
            s = self.avg_side / 2.0
            self.local_vertices = [
                (-s, -s, -s), (s, -s, -s), (s, s, -s), (-s, s, -s),
                (-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s),
            ]
            self.faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
                          (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
            self.edges = [(0, 1), (1, 2), (2, 3), (3, 0),
                          (4, 5), (5, 6), (6, 7), (7, 4),
                          (0, 4), (1, 5), (2, 6), (3, 7)]

        elif st == "pyramid":
            half_base = self.avg_side * 0.55
            base_y = half_base * 0.5
            apex_y = -self.avg_side * 0.85
            self.local_vertices = [
                (-half_base, base_y, -half_base),
                (half_base, base_y, -half_base),
                (half_base, base_y, half_base),
                (-half_base, base_y, half_base),
                (0.0, apex_y, 0.0),
            ]
            self.faces = [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
            self.edges = [(0, 1), (1, 2), (2, 3), (3, 0),
                          (0, 4), (1, 4), (2, 4), (3, 4)]

        elif st == "sphere":
            radius = self.avg_side / 2.0
            verts, faces, edges = generate_uv_sphere(radius, n_lat=5, n_lon=8)
            self.local_vertices = verts
            self.faces = faces
            self.edges = edges

        else:
            half_d = self.depth / 2.0
            self.local_vertices = (
                [(x, y, -half_d) for x, y in rel] +
                [(x, y, half_d) for x, y in rel]
            )
            self.faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
                          (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
            self.edges = [(0, 1), (1, 2), (2, 3), (3, 0),
                          (4, 5), (5, 6), (6, 7), (7, 4),
                          (0, 4), (1, 5), (2, 6), (3, 7)]

    def get_faces(self):
        return self.faces

    def get_edges(self):
        return self.edges

    def get_points(self):
        cx, cy = self.get_center()
        return [(cx, cy)]

    def get_center(self):
        return int(self.center[0]), int(self.center[1])

    def set_drag_offset(self, point):
        cx, cy = self.get_center()
        self.drag_offset = (point[0] - cx, point[1] - cy)

    def move(self, dx, dy):
        self.center = (self.center[0] + dx, self.center[1] + dy)

    def move_to(self, point):
        cx, cy = self.get_center()
        ox, oy = getattr(self, "drag_offset", (0, 0))
        target = (point[0] - ox, point[1] - oy)
        self.move(target[0] - cx, target[1] - cy)

    def _rotation_matrix(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cr, sr = math.cos(self.roll), math.sin(self.roll)

        ry = np.array([
            [cy, 0, sy],
            [0, 1, 0],
            [-sy, 0, cy]
        ], dtype=np.float32)

        rx = np.array([
            [1, 0, 0],
            [0, cp, -sp],
            [0, sp, cp]
        ], dtype=np.float32)

        rz = np.array([
            [cr, -sr, 0],
            [sr, cr, 0],
            [0, 0, 1]
        ], dtype=np.float32)

        return rz @ rx @ ry

    def get_3d_vertices(self):
        rotation = self._rotation_matrix()
        result = []
        for x, y, z in self.local_vertices:
            local = np.array([x, y, z], dtype=np.float32) * self.scale
            result.append(rotation @ local)
        return result

    def project_vertices(self):
        cx, cy = self.get_center()
        vertices = self.get_3d_vertices()

        camera_distance = max(280.0, self.depth * 5.0)
        result = []

        for v in vertices:
            x, y, z = map(float, v)
            denominator = max(100.0, camera_distance - z)
            scale = camera_distance / denominator
            result.append((
                int(cx + x * scale),
                int(cy + y * scale)
            ))

        return result

    def contains(self, point):
        projected = self.project_vertices()
        hull = cv2.convexHull(np.array(projected, dtype=np.int32))
        if len(hull) < 3:
            return False
        return cv2.pointPolygonTest(hull, point, False) >= -FIST_HIT_PADDING

    def begin_rotation(self, point):
        self.previous_rotation_point = point

    def rotate_from_hand(self, point):
        if self.previous_rotation_point is None:
            self.previous_rotation_point = point
            return

        dx = point[0] - self.previous_rotation_point[0]
        dy = point[1] - self.previous_rotation_point[1]

        self.yaw += dx * ROTATION_SENSITIVITY_X
        self.pitch += dy * ROTATION_SENSITIVITY_Y

        self.yaw = math.fmod(self.yaw, math.tau)
        self.pitch = math.fmod(self.pitch, math.tau)

        self.previous_rotation_point = point

    def end_rotation(self):
        self.previous_rotation_point = None


# =========================================================
# DRAWING QUADRILATERAL CLASS
# =========================================================

class DrawingQuadrilateral:
    def __init__(self, index_left, thumb_left, thumb_right, index_right):
        self.index_left = index_left
        self.thumb_left = thumb_left
        self.thumb_right = thumb_right
        self.index_right = index_right
        self.finished = False
        self.selected = False
        self.drag_offset = (0, 0)

    def update(self, index_left, thumb_left, thumb_right, index_right):
        if self.finished:
            return
        self.index_left = index_left
        self.thumb_left = thumb_left
        self.thumb_right = thumb_right
        self.index_right = index_right

    def get_points(self):
        return [self.index_left, self.thumb_left, self.thumb_right, self.index_right]

    def get_center(self):
        return polygon_center(self.get_points())

    def finish(self):
        self.finished = True

    def contains(self, point):
        points = self.get_points()
        if len(points) < 3:
            return False
        polygon = np.array(points, dtype=np.int32)
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    def move(self, dx, dy):
        self.index_left = (self.index_left[0] + dx, self.index_left[1] + dy)
        self.thumb_left = (self.thumb_left[0] + dx, self.thumb_left[1] + dy)
        self.thumb_right = (self.thumb_right[0] + dx, self.thumb_right[1] + dy)
        self.index_right = (self.index_right[0] + dx, self.index_right[1] + dy)

    def move_to(self, target_point):
        if hasattr(self, 'drag_offset'):
            center = self.get_center()
            new_center = (target_point[0] - self.drag_offset[0],
                         target_point[1] - self.drag_offset[1])
            dx = new_center[0] - center[0]
            dy = new_center[1] - center[1]
            self.move(dx, dy)

    def set_drag_offset(self, pinch_point):
        center = self.get_center()
        self.drag_offset = (pinch_point[0] - center[0],
                           pinch_point[1] - center[1])

    def draw(self, frame):
        points = self.get_points()
        polygon = np.array(points, dtype=np.int32)
        
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon], BLUE)
        frame[:] = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
        
        glow = np.zeros_like(frame)
        thickness = 15 if self.selected else 10
        glow_color = YELLOW if self.selected else GLOW_BLUE
        cv2.polylines(glow, [polygon], True, glow_color, thickness, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 12)
        frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.5, 0)
        
        border_width = 5 if self.selected else 3
        border_color = YELLOW if self.selected else LIGHT_BLUE
        cv2.polylines(frame, [polygon], True, border_color, border_width, cv2.LINE_AA)
        
        cx, cy = polygon_center(points)
        for point in points:
            ix = int(cx + (point[0] - cx) * 0.75)
            iy = int(cy + (point[1] - cy) * 0.75)
            cv2.line(frame, (cx, cy), (ix, iy), (255, 200, 100), 1, cv2.LINE_AA)
        
        radius = 10 if self.selected else 7
        for point in points:
            cv2.circle(frame, point, radius, glow_color, -1, cv2.LINE_AA)
            if self.selected:
                cv2.circle(frame, point, radius, YELLOW, 2, cv2.LINE_AA)

# =========================================================
# SHAPE HIT TESTING
# =========================================================

def shape_contains_point(shape, point, padding=PINCH_HIT_PADDING):
    try:
        if isinstance(shape, DrawingQuadrilateral):
            vertices = shape.get_points()
        elif isinstance(shape, ThreeDQuadrilateral):
            vertices = shape.project_vertices()
        else:
            vertices = shape.get_vertices()

        if len(vertices) < 3:
            return False

        polygon = np.array(vertices, dtype=np.int32)
        signed_distance = cv2.pointPolygonTest(polygon, point, True)
        return signed_distance >= -padding
    except Exception:
        return False


def find_shape_at_point(shapes, point):
    for shape in reversed(shapes):
        if shape_contains_point(shape, point):
            return shape
    return None

# =========================================================
# RESIZE FUNCTIONS
# =========================================================

def calculate_directional_resize(hand_pos, prev_hand_pos, shape_center, shape_points):
    dx = hand_pos[0] - prev_hand_pos[0]
    dy = hand_pos[1] - prev_hand_pos[1]
    
    dist_from_center = distance(hand_pos, shape_center)
    prev_dist_from_center = distance(prev_hand_pos, shape_center)
    delta_dist = dist_from_center - prev_dist_from_center
    
    vec_x = hand_pos[0] - shape_center[0]
    vec_y = hand_pos[1] - shape_center[1]
    vec_len = max(math.hypot(vec_x, vec_y), 1)
    norm_x, norm_y = vec_x / vec_len, vec_y / vec_len
    
    scale_factor = 1.0 + (delta_dist / 300.0)
    scale_factor = max(0.85, min(1.15, scale_factor))
    
    scale_x = 1.0 + (norm_x * (scale_factor - 1.0) * 0.5)
    scale_y = 1.0 + (norm_y * (scale_factor - 1.0) * 0.5)
    
    return max(0.85, min(1.15, scale_x)), max(0.85, min(1.15, scale_y))

def resize_shape_directional_improved(shape, scale_x, scale_y, shape_center, hand_id):
    if isinstance(shape, DrawingQuadrilateral):
        points = shape.get_points()
        new_points = []
        for p in points:
            dx = p[0] - shape_center[0]
            dy = p[1] - shape_center[1]
            new_points.append((int(shape_center[0] + dx * scale_x), int(shape_center[1] + dy * scale_y)))
        
        if len(new_points) >= 4:
            shape.index_left, shape.thumb_left, shape.thumb_right, shape.index_right = new_points
            
    elif isinstance(shape, ThreeDQuadrilateral):
        avg_scale = (scale_x + scale_y) / 2.0
        shape.scale = max(0.3, min(shape.scale * avg_scale, 4.0))

    elif isinstance(shape, GlassShape):
        new_contacts = []
        for contact in shape.contacts:
            dx = contact[0] - shape_center[0]
            dy = contact[1] - shape_center[1]
            new_contacts.append((int(shape_center[0] + dx * scale_x), int(shape_center[1] + dy * scale_y)))
        shape.contacts = new_contacts
        shape.center = polygon_center(new_contacts)

# =========================================================
# DRAW FUNCTIONS
# =========================================================

def draw_hand(frame, points):
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (9, 10), (10, 11), (11, 12),
        (13, 14), (14, 15), (15, 16),
        (17, 18), (18, 19), (19, 20),
        (5, 9), (9, 13), (13, 17), (0, 17)
    ]
    
    for a, b in connections:
        cv2.line(frame, points[a], points[b], (120, 180, 255), 2, cv2.LINE_AA)
    
    for point in points:
        cv2.circle(frame, point, 4, (255, 220, 100), -1, cv2.LINE_AA)

def draw_3d_quadrilateral(frame, shape):
    projected = shape.project_vertices()
    vertices3d = shape.get_3d_vertices()
    faces = shape.get_faces()

    face_data = []
    for face in faces:
        z_avg = sum(float(vertices3d[i][2]) for i in face) / len(face)
        face_data.append((z_avg, face))
    face_data.sort(key=lambda item: item[0])

    overlay = frame.copy()
    for _, face in face_data:
        polygon = np.array([projected[i] for i in face], dtype=np.int32)
        cv2.fillPoly(overlay, [polygon], BLUE)
    frame[:] = cv2.addWeighted(overlay, 0.20, frame, 0.80, 0)

    hull_points = np.array(projected, dtype=np.int32)
    if len(hull_points) >= 3:
        hull = cv2.convexHull(hull_points)
        glow = np.zeros_like(frame)
        glow_color = YELLOW if shape.selected else GLOW_BLUE
        cv2.polylines(glow, [hull], True, glow_color, 12 if shape.selected else 8, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 10)
        frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.35, 0)

    face_color = YELLOW if shape.selected else LIGHT_BLUE
    for _, face in face_data:
        polygon = np.array([projected[i] for i in face], dtype=np.int32)
        cv2.polylines(frame, [polygon], True, face_color, 1, cv2.LINE_AA)

    edge_color = YELLOW if shape.selected else LIGHT_BLUE
    edge_width = 3 if shape.selected else 2
    for a, b in shape.get_edges():
        cv2.line(frame, projected[a], projected[b], edge_color, edge_width, cv2.LINE_AA)

    if shape.selected:
        cx, cy = shape.get_center()
        cv2.circle(frame, (cx, cy), 8, YELLOW, -1, cv2.LINE_AA)


def draw_glass_shape(frame, shape):
    vertices = shape.get_vertices()
    if len(vertices) < 3:
        return
    
    polygon = np.array(vertices, dtype=np.int32)
    
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], BLUE)
    frame[:] = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
    
    glow = np.zeros_like(frame)
    thickness = 15 if shape.selected else 10
    glow_color = YELLOW if shape.selected else GLOW_BLUE
    cv2.polylines(glow, [polygon], True, glow_color, thickness, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 12)
    frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.5, 0)
    
    border_width = 5 if shape.selected else 3
    border_color = YELLOW if shape.selected else LIGHT_BLUE
    cv2.polylines(frame, [polygon], True, border_color, border_width, cv2.LINE_AA)
    
    cx, cy = shape.center
    for point in vertices:
        ix = int(cx + (point[0] - cx) * 0.75)
        iy = int(cy + (point[1] - cy) * 0.75)
        cv2.line(frame, (cx, cy), (ix, iy), (255, 200, 100), 1, cv2.LINE_AA)

# =========================================================
# SHAPE-PICKER BUTTON & POPUP MENU (UI)
# =========================================================

def get_button_center(width, height):
    return (width // 2, height - 120)

def get_menu_positions(width, height):
    button_center = get_button_center(width, height)
    count = len(SHAPE_MENU_ITEMS)
    start_x = button_center[0] - MENU_ITEM_SPACING * (count - 1) / 2
    item_y = button_center[1] - MENU_Y_OFFSET
    positions = []
    for i, item in enumerate(SHAPE_MENU_ITEMS):
        cx = int(start_x + i * MENU_ITEM_SPACING)
        positions.append({
            "type": item["type"],
            "label": item["label"],
            "center": (cx, int(item_y)),
        })
    return positions

def draw_shape_icon(frame, center, radius, shape_type, color, thickness=2):
    cx, cy = int(center[0]), int(center[1])
    r = int(radius * 0.62)

    if shape_type == "sphere":
        cv2.circle(frame, (cx, cy), r, color, thickness, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (r, max(2, int(r * 0.38))), 0, 0, 360, color, 1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (max(2, int(r * 0.38)), r), 0, 0, 360, color, 1, cv2.LINE_AA)

    elif shape_type == "pyramid":
        apex = (cx, cy - r)
        base_l = (cx - r, cy + int(r * 0.55))
        base_r = (cx + r, cy + int(r * 0.55))
        base_back = (cx + int(r * 0.35), cy + int(r * 0.15))
        cv2.line(frame, apex, base_l, color, thickness, cv2.LINE_AA)
        cv2.line(frame, apex, base_r, color, thickness, cv2.LINE_AA)
        cv2.line(frame, apex, base_back, color, 1, cv2.LINE_AA)
        cv2.line(frame, base_l, base_r, color, thickness, cv2.LINE_AA)
        cv2.line(frame, base_l, base_back, color, 1, cv2.LINE_AA)
        cv2.line(frame, base_r, base_back, color, 1, cv2.LINE_AA)

    elif shape_type == "cube":
        s = int(r * 0.72)
        off = int(r * 0.38)
        front = [(cx - s, cy - s + off), (cx + s - off, cy - s + off),
                 (cx + s - off, cy + s), (cx - s, cy + s)]
        back = [(x + off, y - off) for x, y in front]
        cv2.polylines(frame, [np.array(front, dtype=np.int32)], True, color, thickness, cv2.LINE_AA)
        cv2.polylines(frame, [np.array(back, dtype=np.int32)], True, color, 1, cv2.LINE_AA)
        for f, b in zip(front, back):
            cv2.line(frame, f, b, color, 1, cv2.LINE_AA)

    else:
        s = int(r * 0.85)
        h = int(r * 0.5)
        off = int(r * 0.3)
        front = [(cx - s, cy - h + off), (cx + s, cy - h + off),
                 (cx + s, cy + h), (cx - s, cy + h)]
        back = [(x + off, y - off) for x, y in front]
        cv2.polylines(frame, [np.array(front, dtype=np.int32)], True, color, thickness, cv2.LINE_AA)
        cv2.polylines(frame, [np.array(back, dtype=np.int32)], True, color, 1, cv2.LINE_AA)
        for f, b in zip(front, back):
            cv2.line(frame, f, b, color, 1, cv2.LINE_AA)

def draw_shape_button(frame, width, height, current_type, hovered, flash_frames):
    center = get_button_center(width, height)
    active = hovered or flash_frames > 0
    color = YELLOW if active else LIGHT_BLUE
    radius = BUTTON_RADIUS + (6 if flash_frames > 0 else 0)

    glow = np.zeros_like(frame)
    cv2.circle(glow, center, radius + 10, YELLOW if hovered else GLOW_BLUE, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), 14)
    frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.45, 0)

    cv2.circle(frame, center, radius, (20, 14, 8), -1, cv2.LINE_AA)
    cv2.circle(frame, center, radius, color, 3, cv2.LINE_AA)
    cv2.circle(frame, center, max(1, radius - 6), color, 1, cv2.LINE_AA)

    draw_shape_icon(frame, center, radius, current_type, color, 2)

def draw_shape_menu(frame, width, height, current_type, hovered_type):
    positions = get_menu_positions(width, height)
    if not positions:
        return

    panel_top = positions[0]["center"][1] - MENU_ITEM_RADIUS - 45
    panel_bottom = positions[0]["center"][1] + MENU_ITEM_RADIUS + 32
    panel_left = positions[0]["center"][0] - MENU_ITEM_RADIUS - 25
    panel_right = positions[-1]["center"][0] + MENU_ITEM_RADIUS + 25

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_left, panel_top), (panel_right, panel_bottom), (30, 20, 10), -1)
    frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    cv2.rectangle(frame, (panel_left, panel_top), (panel_right, panel_bottom), LIGHT_BLUE, 1, cv2.LINE_AA)

    for item in positions:
        is_hovered = (hovered_type == item["type"])
        is_active = (current_type == item["type"])
        color = YELLOW if is_hovered else (GREEN if is_active else LIGHT_BLUE)

        glow = np.zeros_like(frame)
        cv2.circle(glow, item["center"], MENU_ITEM_RADIUS + 6,
                   YELLOW if is_hovered else GLOW_BLUE, -1)
        glow = cv2.GaussianBlur(glow, (0, 0), 10)
        frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.30, 0)

        cv2.circle(frame, item["center"], MENU_ITEM_RADIUS, (25, 15, 10), -1, cv2.LINE_AA)
        cv2.circle(frame, item["center"], MENU_ITEM_RADIUS, color, 3 if is_hovered else 2, cv2.LINE_AA)
        draw_shape_icon(frame, item["center"], MENU_ITEM_RADIUS, item["type"], color, 2)

# =========================================================
# CREATE MEDIAPIPE
# =========================================================

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65
)

# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Camera could not be opened.")

# =========================================================
# STATES
# =========================================================

shapes = []
line_points = []
drawing_line = False
drawing_rectangle = False
line_start_point = None
line_end_point = None
current_rectangle = None
selected_shape = None
selected_hand_id = None
previous_drag_position = None
previous_pinch_state = {1: False, 2: False}
resize_mode = False
resize_hand1_prev = None
resize_hand2_prev = None
resize_shape_center = None
rotation_mode = False
rotation_hand_id = None
rotation_shape = None
previous_fist_state = {1: False, 2: False}

selected_shape_type = "cuboid"
shape_menu_open = False
ui_pinch_state = {1: False, 2: False}
button_flash = 0

timestamp_ms = 0

# =========================================================
# MAIN LOOP
# =========================================================

with HandLandmarker.create_from_options(options) as landmarker:
    
    while True:
        
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        
        hands = []
        for hand_landmarks in result.hand_landmarks:
            points = landmarks_to_points(hand_landmarks, width, height)
            hands.append(points)
            draw_hand(frame, points)
            
            if is_pinch_gesture(points):
                pinch_point = get_pinch_point(points)
                cv2.circle(frame, pinch_point, 20, ORANGE, 2, cv2.LINE_AA)
                cv2.circle(frame, pinch_point, 10, ORANGE, -1, cv2.LINE_AA)

        # =========================================================
        # SHAPE-PICKER BUTTON & MENU
        # =========================================================

        button_center = get_button_center(width, height)
        menu_positions = get_menu_positions(width, height) if shape_menu_open else []
        hovered_menu_type = None
        button_hovered = False
        ui_active_hands = set()

        for hand_id, hand_points in enumerate(hands[:2], start=1):
            raw_pinch = is_pinch_gesture_hysteresis(hand_points, ui_pinch_state.get(hand_id, False))
            cursor = get_pinch_point(hand_points)
            clicked_now = raw_pinch and not ui_pinch_state.get(hand_id, False)

            near_button = distance(cursor, button_center) <= BUTTON_RADIUS + UI_HIT_PADDING

            if shape_menu_open:
                for item in menu_positions:
                    if distance(cursor, item["center"]) <= MENU_ITEM_RADIUS + UI_HIT_PADDING:
                        hovered_menu_type = item["type"]
                        near_button = False
                        break

            if near_button:
                button_hovered = True
                ui_active_hands.add(hand_id)
                if clicked_now:
                    shape_menu_open = not shape_menu_open
                    button_flash = CLICK_FLASH_FRAMES
            elif shape_menu_open and hovered_menu_type is not None:
                ui_active_hands.add(hand_id)
                if clicked_now:
                    selected_shape_type = hovered_menu_type
                    shape_menu_open = False
                    button_flash = CLICK_FLASH_FRAMES

            ui_pinch_state[hand_id] = raw_pinch

        if button_flash > 0:
            button_flash -= 1
        
        # =========================================================
        # TWO HANDS LOGIC
        # =========================================================

        if len(hands) == 2:
            
            try:
                hand1, hand2 = hands[0], hands[1]
                
                only_index1_open = is_only_index_open(hand1)
                only_index2_open = is_only_index_open(hand2)
                other_fingers_open1 = is_other_fingers_open(hand1)
                other_fingers_open2 = is_other_fingers_open(hand2)
                
                pinch1 = is_pinch_gesture_hysteresis(hand1, previous_pinch_state.get(1, False))
                pinch2 = is_pinch_gesture_hysteresis(hand2, previous_pinch_state.get(2, False))
                pinch1 = pinch1 and (1 not in ui_active_hands)
                pinch2 = pinch2 and (2 not in ui_active_hands)
                pinch_point1 = get_pinch_point(hand1)
                pinch_point2 = get_pinch_point(hand2)
                fist1 = is_strong_fist(hand1)
                fist2 = is_strong_fist(hand2)
                fist_point1 = tuple(hand1[WRIST])
                fist_point2 = tuple(hand2[WRIST])
                
                index_contact = detect_index_contact(hand1, hand2)
                thumb_contact = detect_thumb_contact(hand1, hand2)
                
                # =============================================
                # 3D FIST ROTATION MODE
                # =============================================
                active_fist_point = None
                active_fist_id = None

                if fist1:
                    active_fist_point = fist_point1
                    active_fist_id = 1
                elif fist2:
                    active_fist_point = fist_point2
                    active_fist_id = 2

                if not resize_mode and active_fist_point is not None and not pinch1 and not pinch2:
                    if rotation_mode and rotation_shape is not None and rotation_hand_id == active_fist_id:
                        rotation_shape.rotate_from_hand(active_fist_point)
                    else:
                        candidate = find_shape_at_point(shapes, active_fist_point)
                        if isinstance(candidate, ThreeDQuadrilateral):
                            rotation_mode = True
                            rotation_hand_id = active_fist_id
                            rotation_shape = candidate
                            selected_shape = candidate
                            selected_hand_id = active_fist_id
                            candidate.selected = True
                            candidate.begin_rotation(active_fist_point)

                elif rotation_mode and active_fist_point is None:
                    if rotation_shape is not None:
                        rotation_shape.end_rotation()
                        rotation_shape.selected = False
                    rotation_mode = False
                    rotation_hand_id = None
                    rotation_shape = None
                    selected_shape = None
                    selected_hand_id = None

                # =============================================
                # RESIZE MODE
                # =============================================
                
                both_pinch_on_same_shape = False
                target_shape = None
                
                if pinch1 and pinch2 and selected_shape is None and not resize_mode:
                    shape_for_hand1 = None
                    shape_for_hand2 = None
                    
                    for shape in reversed(shapes):
                        if hasattr(shape, "contains"):
                            if shape.contains(pinch_point1) and shape_for_hand1 is None:
                                shape_for_hand1 = shape
                            if shape.contains(pinch_point2) and shape_for_hand2 is None:
                                shape_for_hand2 = shape
                            
                            if shape_for_hand1 is not None and shape_for_hand2 is not None:
                                break
                    
                    if shape_for_hand1 is not None and shape_for_hand1 == shape_for_hand2:
                        both_pinch_on_same_shape = True
                        target_shape = shape_for_hand1
                
                if both_pinch_on_same_shape and not resize_mode and not rotation_mode:
                    resize_mode = True
                    selected_shape = target_shape
                    selected_hand_id = 3
                    if hasattr(selected_shape, "selected"):
                        selected_shape.selected = True
                    
                    resize_hand1_prev = pinch_point1
                    resize_hand2_prev = pinch_point2
                    
                    if hasattr(selected_shape, "get_points"):
                        resize_shape_center = polygon_center(selected_shape.get_points())
                    else:
                        resize_shape_center = polygon_center(selected_shape.contacts)
                
                elif resize_mode and selected_shape is not None and pinch1 and pinch2:
                    scale_x1, scale_y1 = calculate_directional_resize(
                        pinch_point1, resize_hand1_prev, resize_shape_center,
                        get_shape_points(selected_shape)
                    )
                    
                    scale_x2, scale_y2 = calculate_directional_resize(
                        pinch_point2, resize_hand2_prev, resize_shape_center,
                        get_shape_points(selected_shape)
                    )
                    
                    scale_x = max(0.85, min(1.15, (scale_x1 + scale_x2) / 2))
                    scale_y = max(0.85, min(1.15, (scale_y1 + scale_y2) / 2))
                    
                    resize_shape_directional_improved(
                        selected_shape, scale_x, scale_y, resize_shape_center, 3
                    )
                    
                    resize_hand1_prev = pinch_point1
                    resize_hand2_prev = pinch_point2
                    
                    if hasattr(selected_shape, "get_points"):
                        resize_shape_center = polygon_center(selected_shape.get_points())
                    else:
                        resize_shape_center = polygon_center(selected_shape.contacts)
                
                elif resize_mode and (not pinch1 or not pinch2):
                    resize_mode = False
                    if selected_shape is not None and hasattr(selected_shape, "selected"):
                        selected_shape.selected = False
                    selected_shape = None
                    selected_hand_id = None
                    previous_drag_position = None
                    resize_hand1_prev = None
                    resize_hand2_prev = None
                    resize_shape_center = None
                
                # =============================================
                # HANDLE SHAPE MOVEMENT WITH PINCH
                # =============================================
                
                elif not resize_mode and not rotation_mode:
                    
                    pinch_started1 = pinch1 and not previous_pinch_state.get(1, False)
                    pinch_ended1 = not pinch1 and previous_pinch_state.get(1, False)
                    
                    if pinch_started1:
                        found_shape = None
                        for shape in reversed(shapes):
                            if hasattr(shape, "contains") and shape.contains(pinch_point1):
                                found_shape = shape
                                break
                        
                        if found_shape is not None:
                            if selected_shape is None or selected_hand_id == 1:
                                selected_shape = found_shape
                                selected_hand_id = 1
                                if hasattr(selected_shape, "selected"):
                                    selected_shape.selected = True
                                
                                if hasattr(selected_shape, "set_drag_offset"):
                                    selected_shape.set_drag_offset(pinch_point1)
                                
                                previous_drag_position = pinch_point1
                    
                    elif pinch_ended1 and selected_hand_id == 1:
                        if selected_shape is not None and hasattr(selected_shape, "selected"):
                            selected_shape.selected = False
                        selected_shape = None
                        selected_hand_id = None
                        previous_drag_position = None
                    
                    elif pinch1 and selected_hand_id == 1 and selected_shape is not None:
                        if previous_drag_position is not None:
                            if hasattr(selected_shape, "move_to"):
                                selected_shape.move_to(pinch_point1)
                            else:
                                dx = pinch_point1[0] - previous_drag_position[0]
                                dy = pinch_point1[1] - previous_drag_position[1]
                                if abs(dx) > 1 or abs(dy) > 1:
                                    selected_shape.move(dx, dy)
                            
                            previous_drag_position = pinch_point1
                    
                    previous_pinch_state[1] = pinch1
                    
                    pinch_started2 = pinch2 and not previous_pinch_state.get(2, False)
                    pinch_ended2 = not pinch2 and previous_pinch_state.get(2, False)
                    
                    if pinch_started2:
                        found_shape = None
                        for shape in reversed(shapes):
                            if hasattr(shape, "contains") and shape.contains(pinch_point2):
                                found_shape = shape
                                break
                        
                        if found_shape is not None:
                            if selected_shape is None or selected_hand_id == 2:
                                selected_shape = found_shape
                                selected_hand_id = 2
                                if hasattr(selected_shape, "selected"):
                                    selected_shape.selected = True
                                
                                if hasattr(selected_shape, "set_drag_offset"):
                                    selected_shape.set_drag_offset(pinch_point2)
                                
                                previous_drag_position = pinch_point2
                    
                    elif pinch_ended2 and selected_hand_id == 2:
                        if selected_shape is not None and hasattr(selected_shape, "selected"):
                            selected_shape.selected = False
                        selected_shape = None
                        selected_hand_id = None
                        previous_drag_position = None
                    
                    elif pinch2 and selected_hand_id == 2 and selected_shape is not None:
                        if previous_drag_position is not None:
                            if hasattr(selected_shape, "move_to"):
                                selected_shape.move_to(pinch_point2)
                            else:
                                dx = pinch_point2[0] - previous_drag_position[0]
                                dy = pinch_point2[1] - previous_drag_position[1]
                                if abs(dx) > 1 or abs(dy) > 1:
                                    selected_shape.move(dx, dy)
                            
                            previous_drag_position = pinch_point2
                    
                    previous_pinch_state[2] = pinch2
                    previous_fist_state[1] = fist1
                    previous_fist_state[2] = fist2
                    
                    # =============================================
                    # RECTANGLE (BASE SHAPE) LOGIC
                    # =============================================
                    
                    if selected_shape is None:
                        
                        can_start_rectangle = (index_contact and thumb_contact and 
                                              only_index1_open and only_index2_open)
                        can_finish_rectangle = (other_fingers_open1 or other_fingers_open2)
                        
                        if drawing_rectangle:
                            if can_finish_rectangle:
                                if current_rectangle is not None:
                                    current_rectangle.finish()
                                    if current_rectangle in shapes:
                                        idx = shapes.index(current_rectangle)
                                        shapes[idx] = ThreeDQuadrilateral(
                                            current_rectangle.get_points(),
                                            shape_type=selected_shape_type
                                        )
                                drawing_rectangle = False
                                current_rectangle = None
                            elif (not only_index1_open or not only_index2_open):
                                if current_rectangle is not None and current_rectangle in shapes:
                                    shapes.remove(current_rectangle)
                                drawing_rectangle = False
                                current_rectangle = None
                            else:
                                if current_rectangle is not None and not current_rectangle.finished:
                                    current_rectangle.update(
                                        hand1[INDEX_TIP], hand1[THUMB_TIP],
                                        hand2[THUMB_TIP], hand2[INDEX_TIP]
                                    )
                        else:
                            if can_start_rectangle and not drawing_line and not shape_menu_open:
                                drawing_rectangle = True
                                current_rectangle = DrawingQuadrilateral(
                                    hand1[INDEX_TIP], hand1[THUMB_TIP],
                                    hand2[THUMB_TIP], hand2[INDEX_TIP]
                                )
                                shapes.append(current_rectangle)
                        
                        # =============================================
                        # LINE LOGIC
                        # =============================================
                        
                        if not drawing_rectangle:
                            can_start_line = (index_contact and only_index1_open and only_index2_open)
                            can_finish_line = (other_fingers_open1 or other_fingers_open2)
                            
                            if drawing_line:
                                if can_finish_line:
                                    if line_start_point is not None and line_end_point is not None:
                                        line_points.append((line_start_point, line_end_point))
                                    drawing_line = False
                                    line_start_point = None
                                    line_end_point = None
                                elif (not only_index1_open or not only_index2_open):
                                    drawing_line = False
                                    line_start_point = None
                                    line_end_point = None
                                else:
                                    line_start_point = hand1[INDEX_TIP]
                                    line_end_point = hand2[INDEX_TIP]
                            else:
                                if can_start_line:
                                    drawing_line = True
                                    line_start_point = hand1[INDEX_TIP]
                                    line_end_point = hand2[INDEX_TIP]
            
            except Exception as e:
                drawing_line = False
                line_start_point = None
                line_end_point = None
                drawing_rectangle = False
                current_rectangle = None
                resize_mode = False

        # =========================================================
        # ONE HAND LOGIC
        # =========================================================

        elif len(hands) == 1:
            try:
                hand = hands[0]
                was_pinching = previous_pinch_state.get(1, False)
                pinch = is_pinch_gesture_hysteresis(hand, was_pinching)
                if 1 in ui_active_hands:
                    pinch = False
                pinch_point = get_pinch_point(hand)

                pinch_started = pinch and not was_pinching
                pinch_ended = (not pinch) and was_pinching

                fist = is_strong_fist(hand)
                fist_point = tuple(hand[WRIST])
                was_fist = previous_fist_state.get(1, False)
                fist_started = fist and not was_fist
                fist_ended = (not fist) and was_fist

                if fist_started and not pinch:
                    candidate = find_shape_at_point(shapes, fist_point)
                    if isinstance(candidate, ThreeDQuadrilateral):
                        rotation_mode = True
                        rotation_hand_id = 1
                        rotation_shape = candidate
                        selected_shape = candidate
                        selected_hand_id = 1
                        candidate.selected = True
                        candidate.begin_rotation(fist_point)

                elif fist and rotation_mode and rotation_hand_id == 1:
                    if rotation_shape is not None:
                        rotation_shape.rotate_from_hand(fist_point)

                elif fist_ended and rotation_mode and rotation_hand_id == 1:
                    if rotation_shape is not None:
                        rotation_shape.end_rotation()
                        rotation_shape.selected = False
                    rotation_mode = False
                    rotation_hand_id = None
                    rotation_shape = None
                    selected_shape = None
                    selected_hand_id = None

                previous_fist_state[1] = fist

                if not rotation_mode:
                    if pinch_started:
                        found_shape = find_shape_at_point(shapes, pinch_point)

                        if found_shape is not None and selected_shape is None:
                            selected_shape = found_shape
                            selected_hand_id = 1

                            if hasattr(selected_shape, "selected"):
                                selected_shape.selected = True

                            if hasattr(selected_shape, "set_drag_offset"):
                                selected_shape.set_drag_offset(pinch_point)

                            previous_drag_position = pinch_point

                    elif pinch and selected_shape is not None and selected_hand_id == 1:
                        if previous_drag_position is None:
                            previous_drag_position = pinch_point

                        if hasattr(selected_shape, "move_to"):
                            selected_shape.move_to(pinch_point)
                        else:
                            dx = pinch_point[0] - previous_drag_position[0]
                            dy = pinch_point[1] - previous_drag_position[1]
                            if dx or dy:
                                selected_shape.move(dx, dy)

                        previous_drag_position = pinch_point

                    elif pinch_ended:
                        if selected_shape is not None and selected_hand_id == 1:
                            if hasattr(selected_shape, "selected"):
                                selected_shape.selected = False

                        selected_shape = None
                        selected_hand_id = None
                        previous_drag_position = None
                previous_pinch_state[1] = pinch

            except Exception as e:
                if selected_shape is not None and hasattr(selected_shape, "selected"):
                    selected_shape.selected = False
                selected_shape = None
                selected_hand_id = None
                previous_drag_position = None
                previous_pinch_state[1] = False

        # =========================================================
        # NO HAND
        # =========================================================

        else:
            if rotation_mode and rotation_shape is not None:
                rotation_shape.end_rotation()
                rotation_shape.selected = False
            rotation_mode = False
            rotation_hand_id = None
            rotation_shape = None
            previous_fist_state = {1: False, 2: False}

            if selected_shape is not None and hasattr(selected_shape, "selected"):
                selected_shape.selected = False

            selected_shape = None
            selected_hand_id = None
            previous_drag_position = None
            previous_pinch_state = {1: False, 2: False}

            if resize_mode:
                resize_mode = False
                if selected_shape is not None and hasattr(selected_shape, "selected"):
                    selected_shape.selected = False
                selected_shape = None
                selected_hand_id = None
            if drawing_line:
                drawing_line = False
                line_start_point = None
                line_end_point = None
            if drawing_rectangle:
                drawing_rectangle = False
                current_rectangle = None
                
        # =================================================
        # DRAW CURRENT LINE
        # =================================================
        
        if drawing_line and line_start_point is not None and line_end_point is not None:
            
            dist = int(distance(line_start_point, line_end_point))
            mid_point = midpoint(line_start_point, line_end_point)
            thickness = max(2, min(8, dist // 20))
            
            cv2.line(frame, line_start_point, line_end_point, LIGHT_BLUE, thickness, cv2.LINE_AA)
            
            glow = np.zeros_like(frame)
            cv2.line(glow, line_start_point, line_end_point, GLOW_BLUE, thickness + 10, cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), 15)
            frame[:] = cv2.addWeighted(frame, 1.0, glow, 0.3, 0)
            
            cv2.circle(frame, line_start_point, 10, GREEN, -1, cv2.LINE_AA)
            cv2.circle(frame, line_start_point, 10, GREEN, 2, cv2.LINE_AA)
            
            cv2.circle(frame, line_end_point, 10, RED, -1, cv2.LINE_AA)
            cv2.circle(frame, line_end_point, 10, RED, 2, cv2.LINE_AA)
        
        # =================================================
        # DRAW SHAPES
        # =================================================
        
        for shape in shapes:
            if isinstance(shape, ThreeDQuadrilateral):
                draw_3d_quadrilateral(frame, shape)
            elif isinstance(shape, DrawingQuadrilateral):
                shape.draw(frame)
            else:
                draw_glass_shape(frame, shape)
        
        # =================================================
        # DRAW SAVED LINES
        # =================================================
        
        for i, (start, end) in enumerate(line_points):
            color = YELLOW if i % 2 == 0 else PURPLE
            cv2.line(frame, start, end, color, 3, cv2.LINE_AA)
            cv2.circle(frame, start, 6, GREEN, -1)
            cv2.circle(frame, start, 6, GREEN, 2)
            cv2.circle(frame, end, 6, RED, -1)
            cv2.circle(frame, end, 6, RED, 2)

        # =================================================
        # UI - SHAPE-PICKER BUTTON + MENU
        # =================================================

        draw_shape_button(frame, width, height, selected_shape_type, button_hovered, button_flash)
        if shape_menu_open:
            draw_shape_menu(frame, width, height, selected_shape_type, hovered_menu_type)
        
        cv2.imshow("Hand Glass Engine", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()
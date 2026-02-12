import cv2
import numpy as np

VIDEO_PATH = r"C:\Users\1_HOME\2_Meenakshi\2_NOW_UNIVISION\pythonProject\New_Pkb_Court_Detection_Updated\pickleball_court_with_players_1.mp4"

# ===============================
# REAL HALF COURT GEOMETRY (meters)
# ===============================
W = 6.10
H = 6.10
MID = 3.05
NVZ = 2.13

# ---- World reference (ONLY corners for homography) ----
real_ref = np.array([
    [0, 0],     # BL
    [W, 0],     # BR
    [W, H],     # TR
    [0, H],     # TL
], dtype=np.float32)

# ---- Full half-court boundary ----
court_polygon = np.array([
    [0, 0],
    [W, 0],
    [W, H],
    [0, H],
], dtype=np.float32)

# ---- Interior lines (derived from geometry) ----
center_line = np.array([
    [MID, 0],
    [MID, H]
], dtype=np.float32)

nvz_line = np.array([
    [0, NVZ],
    [W, NVZ]
], dtype=np.float32)


clicked = []
paused = False
locked = False
freeze = None
Hmat = None


# ===============================
# Mouse click
# ===============================
def mouse(event, x, y, flags, param):
    if not paused or locked:
        return

    if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
        clicked.append([x, y])
        print(f"Point {len(clicked)}:", x, y)


# ===============================
def project(poly, H):
    out = cv2.perspectiveTransform(poly.reshape(-1,1,2), H)
    return out.reshape(-1,2).astype(int)


# ===============================
# Video
# ===============================
cap = cv2.VideoCapture(VIDEO_PATH)

cv2.namedWindow("Court")
cv2.setMouseCallback("Court", mouse)

print("\nSPACE = freeze frame")
print("Click ONLY 4 points in order:")
print("BL → BR → TR → TL")

while True:

    if not paused:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (1280,720))
        freeze = frame.copy()
    else:
        frame = freeze.copy()

    # show clicked points
    for p in clicked:
        cv2.circle(frame, tuple(p), 6, (0,0,255), -1)

    # ===============================
    # Lock homography (ONLY 4 points)
    # ===============================
    if len(clicked) == 4 and not locked:

        img_pts = np.array(clicked, dtype=np.float32)

        Hmat, _ = cv2.findHomography(real_ref, img_pts, cv2.RANSAC, 5)

        locked = True
        paused = False

        print("COURT LOCKED (clean homography)")

    # ===============================
    # Draw full court model
    # ===============================
    if locked:

        outer = project(court_polygon, Hmat)
        center = project(center_line, Hmat)
        nvz = project(nvz_line, Hmat)

        cv2.polylines(frame, [outer], True, (0,255,255), 3)
        cv2.line(frame, tuple(center[0]), tuple(center[1]), (255,0,0), 2)
        cv2.line(frame, tuple(nvz[0]), tuple(nvz[1]), (0,255,0), 2)

    cv2.imshow("Court", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        paused = not paused
        print("Frozen" if paused else "Playing")

    if key == ord('r'):
        clicked.clear()
        locked = False
        paused = False
        print("RESET")

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()

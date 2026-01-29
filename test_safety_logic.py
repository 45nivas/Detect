import sys
from unittest.mock import MagicMock

# -------------------------------------------------------------------------
# 1. Mock the NVIDIA DeepStream Dependencies (pyds, gi)
#    This allows us to run the logic on Windows without the Jetson SDK.
# -------------------------------------------------------------------------
print("[System] Setting up Mock DeepStream Environment...")

# Mock 'gi' and 'gi.repository'
sys.modules["gi"] = MagicMock()
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gst"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()

# Mock 'pyds'
pyds_mock = MagicMock()
sys.modules["pyds"] = pyds_mock

# Define dummy classes to simulate DeepStream Metadata structures
class MockRectParams:
    def __init__(self, left, top, width, height):
        self.left = left
        self.top = top
        self.width = width
        self.height = height
        self.border_color = MagicMock()
        self.border_width = 0

class MockObjectMeta:
    def __init__(self, object_id, class_id, confidence, left, top, width, height):
        self.object_id = object_id
        self.class_id = class_id
        self.confidence = confidence
        self.rect_params = MockRectParams(left, top, width, height)
        # Linked list pointer simulation
        self.next = None 

# -------------------------------------------------------------------------
# 2. Import the actual Probe Logic
# -------------------------------------------------------------------------
# Now that modules are mocked, we can safely import the script
import safety_analytics_probe

print("[System] DeepStream dependencies mocked. Importing logic..." + "\n")

# -------------------------------------------------------------------------
# 3. Define Test Cases
# -------------------------------------------------------------------------
def run_tests():
    # Frame dimensions
    FRAME_W = 1920
    FRAME_H = 1080
    
    # Define the "Machine Zone" as the right 30% of the screen (x > 1344)
    # This matches the logic inside safety_analytics_probe.py: cx > (frame_width * 0.7)

    print(f"--- Configuration ---")
    print(f"Frame Size: {FRAME_W}x{FRAME_H}")
    print(f"Machine Zone Start X: {FRAME_W * 0.7}\n")

    # TEST CASE 1: Person in Safe Zone (Left side)
    # ------------------------------------------------
    # BBox: Left=100, Top=100, W=100, H=200 -> Center=(150, 200)
    safe_person = MockObjectMeta(
        object_id=1, 
        class_id=safety_analytics_probe.PGIE_CLASS_ID_PERSON, 
        confidence=0.9, 
        left=100, top=100, width=100, height=200
    )
    
    is_unsafe_1 = safety_analytics_probe.check_overlap(
        safe_person.rect_params, None, FRAME_W, FRAME_H
    )
    
    print(f"Test 1 (Person @ x=150): {'FAILED' if is_unsafe_1 else 'PASSED (Safe)'}")


    # TEST CASE 2: Person in Danger Zone (Right side)
    # ------------------------------------------------
    # BBox: Left=1800, Top=100, W=100, H=200 -> Center=(1850, 200)
    # 1850 > 1344, should be True
    unsafe_person = MockObjectMeta(
        object_id=2, 
        class_id=safety_analytics_probe.PGIE_CLASS_ID_PERSON, 
        confidence=0.9, 
        left=1800, top=100, width=100, height=200
    )

    is_unsafe_2 = safety_analytics_probe.check_overlap(
        unsafe_person.rect_params, None, FRAME_W, FRAME_H
    )
    
    print(f"Test 2 (Person @ x=1850): {'PASSED (Detected Violation)' if is_unsafe_2 else 'FAILED'}")
    
    if is_unsafe_2:
        print(" -> Alert Triggered Logic Verified.")

    # TEST CASE 3: Not a Person (Forklift)
    # ------------------------------------------------
    # Logic only checks bounding box geometry in check_overlap, 
    # but the probe loop checks class_id. We can verify geometry calculation works regardless.
    forklift = MockObjectMeta(
        object_id=3, 
        class_id=2, # Forklift
        confidence=0.95, 
        left=1800, top=100, width=200, height=200
    )
    # Geometry check
    is_unsafe_3 = safety_analytics_probe.check_overlap(
        forklift.rect_params, None, FRAME_W, FRAME_H
    )
    print(f"Test 3 (Forklift @ x=1900): Geometry says {'Inside Zone' if is_unsafe_3 else 'Outside Zone'}")


if __name__ == "__main__":
    run_tests()

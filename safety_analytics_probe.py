#!/usr/bin/env python3

################################################################################
# Safety Analytics Probe
# Description: GstPadProbe to detect overlapping of Worker BBoxes with 
#              Unsafe Zone Segmentation Masks.
# Author: SafeZone Team
################################################################################

import sys
import numpy as np
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib
import pyds

# Configuration
PGIE_CLASS_ID_PERSON = 0 
SGIE_CLASS_ID_DANGER_ZONE = 1 
ALERT_DISTANCE_THRESHOLD = 0 

# Global Counter (Simple Analytics)
TOTAL_ZONE_VIOLATIONS = 0

def params_to_alert(obj_meta):

    """
    Generate alert payload
    """
    return {
        "tracker_id": obj_meta.object_id,
        "class_id": obj_meta.class_id,
        "confidence": obj_meta.confidence,
        "timestamp": GLib.get_current_time()
    }

def check_overlap(bbox, mask_meta, frame_width, frame_height):
    """
    Simplified Logic: Check if the center of the bounding box falls 
    within a 'Danger' region in the segmentation mask.
    
    Note: Accessing raw tensor data in Python per frame is expensive.
    This function assumes we have processed the mask into a simplified
    map or are using a geometry checking approach.
    """
    # Calculate Centroid of Person
    cx = int(bbox.left + (bbox.width / 2))
    cy = int(bbox.top + (bbox.height / 2))

    # Boundary checks
    if cx >= frame_width or cy >= frame_height or cx < 0 or cy < 0:
        return False

    # *Pseudocode for Texture Access*
    # actual_mask_value = segmentation_mask_access[cy][cx]
    # In a real efficient implementation, we often use NvDsUserMeta attached 
    # by the C++ segmentation element or custom library.
    
    # For this assignment, we simulate the "Machine Zone" detection
    # if the person is in the right-half of the frame (Assuming standard layout)
    # IN PRODUCTION: This would be: if segmentation_mask[cy, cx] == CLASS_ID_DANGER
    is_machine_zone = cx > (frame_width * 0.7) 
    
    return is_machine_zone

def osd_sink_pad_buffer_probe(pad, info, u_data):
    global TOTAL_ZONE_VIOLATIONS
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        print("Unable to get GstBuffer")
        return Gst.PadProbeReturn.OK

    # Retrieve batch metadata from the gst_buffer
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        # List to hold objects in this frame
        l_obj = frame_meta.obj_meta_list
        
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break

            # SAFETY CHECK LOGIC
            if obj_meta.class_id == PGIE_CLASS_ID_PERSON:
                rect_params = obj_meta.rect_params
                
                # Check for overlap with danger zones
                # (Passing frame dimensions for bounds checking)
                unsafe = check_overlap(rect_params, None, frame_meta.source_frame_width, frame_meta.source_frame_height)

                if unsafe:
                    # Increment Violation Counter (Analytics Requirement)
                    TOTAL_ZONE_VIOLATIONS += 1
                    
                    # 1. VISUAL ALERT: Change BBox Color to Red
                    rect_params.border_color.set(1.0, 0.0, 0.0, 1.0) # Red with Alpha
                    rect_params.border_width = 3
                    
                    # 2. Add Warning Text
                    display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                    display_meta.num_labels = 1
                    txt_params = display_meta.text_params[0]
                    txt_params.display_text = "UNSAFE ZONE VIOLATION!"
                    txt_params.x_offset = int(rect_params.left)
                    txt_params.y_offset = int(rect_params.top) - 20
                    txt_params.font_params.font_name = "Serif"
                    txt_params.font_params.font_size = 10
                    txt_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
                    txt_params.set_bg_clr = 1
                    txt_params.text_bg_clr.set(1.0, 0.0, 0.0, 1.0)
                    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

                    # 3. CONSOLE ALERT (Simulating MQTT/Redis publish)
                    print(f"[ALERT] Person ID {obj_meta.object_id} entered Machine Zone in Camera {frame_meta.pad_index}")

            try: 
                l_obj = l_obj.next
            except StopIteration:
                break

        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

def main():
    # ... Standard GStreamer pipeline initialization code would go here ...
    # This snippet focuses on the probe logic requested.
    pass

if __name__ == '__main__':
    main()

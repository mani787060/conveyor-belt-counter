Real-time conveyor belt counter

Reports, live from a fixed camera: objects passed, speed of each object, and belt speed. Classical computer vision, CPU only, no model weights.

Run
pip install -r requirements.txt
# first run: give the real size of the belt rectangle you will click
python conveyor_counter.py --source video.mp4 --length-cm 80 --width-cm 30
# live webcam / phone stream: --source 0   or   --source <stream URL>

Click the four corners, all on the belt, in this order (by direction of travel): 1 upstream far, 2 downstream far, 3 downstream near, 4 upstream near. Press Enter. Calibration is saved to calib.json; use --recalibrate after moving the camera. Outputs: output.mp4 (overlay) and objects.csv.

How it works
Rectification: a homography turns the off-angle view into a top-down view in cm.
Segmentation: pixels whose colour differs from the belt. The belt colour is re-estimated every frame, so lighting changes are absorbed and stopped objects stay visible.
Touching objects: split at the neck on entry; objects tracked separately stay separate using their remembered outline.
Tracking and counting: matching on positions predicted from belt speed; an object is counted once, when it crosses the line. A speed shown with ~ is taken from the belt because the object could not be measured cleanly at that moment (for example while merged with a neighbour).
Belt speed: optical flow on belt texture, independent of the objects.
Setup assumptions
Fixed camera; belt is a fairly uniform colour with small irregular marks (under 1 cm).
Objects differ in colour from the belt and are larger than about 3 x 3 cm.
Travel is one direction, along the length of the clicked rectangle.
Known limitations
Boxes already flush face-to-face when they enter look like one object.
Speed is read on the belt plane, so tall objects read high by about object_height / (camera_height - object_height).
A belt with no visible texture gives no belt speed.
Strong shadows or objects coloured like the belt can break segmentation (a small trained segmentation model would be the next step).
Synthetic test (not a substitute for real footage)
python simulate.py
python conveyor_counter.py --source sim.mp4 --config sim_calib.json --no-show
python evaluate.py

Simulated off-angle belt with slow-down, stop, lighting jumps and touching pairs: 12 of 12 objects counted, about 33 FPS at 640x480 on a 2-core CPU. With one pair placed flush face-to-face (python simulate.py --flush): 11 of 12.

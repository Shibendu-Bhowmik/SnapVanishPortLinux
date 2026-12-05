SnapVanish
Disappear on camera. Reappear on cue.

SnapVanish is a desktop webcam effects project that uses real-time computer vision and hand gestures to create disappearance, particle, and teleportation-style effects. It supports local camera preview and virtual-camera workflows for video calls and streaming.
Features
- Normal Vanish: Flash a two-finger V sign to fade out of the camera frame.
- Particles: Turn your silhouette into drifting particles with the same V gesture.
- Naruto Vanish: Put your palms together for a smoke-and-substitution effect.
- Goku Mode: Hold two fingers at your forehead to trigger a teleport-style effect.
- Virtual camera: Send effects to a compatible virtual camera backend, or capture the preview window in OBS.
- Local processing: Video effects run on your computer, without sending the webcam feed to a server.
Requirements
- Windows or Linux (X11 or Wayland) and a working webcam
- Python and the packages listed in requirements.txt for source-based use
- OBS Studio or another compatible virtual-camera backend for virtual-camera workflows
Quick start
Clone the repository and launch the local menu:
git clone https://github.com/ATLURI0001/SnapVanish.git
cd SnapVanish
.\AVVIA_LOCALE.bat
Choose a mode in the startup menu. For background capture, step out of the camera frame for approximately four seconds, then step back in. If you stay in frame, SnapVanish rebuilds the room behind you instead of using a still photo of you as the clean plate. The plate follows you between rooms: when the scene stops matching the room it was captured in, the background is re-acquired automatically within a couple of seconds, and SPAZIO forces it at any time.
Launch with a specific mode
.\AVVIA_LOCALE.bat --mode normal
.\AVVIA_LOCALE.bat --mode particles
.\AVVIA_LOCALE.bat --mode naruto
.\AVVIA_LOCALE.bat --mode goku
Virtual camera / OBS
.\AVVIA_VIRTUAL.bat
For an OBS window-capture workflow, run AVVIA_OBS.bat, add a Window Capture source in OBS, and select the webcam preview window. If using OBS's virtual camera as the app's output, stop OBS Virtual Camera before launching this app so there is no conflict.
Linux
-----
The Linux port uses V4L2 for camera capture and shell launchers instead of the `.bat` files. The app itself is identical: same gestures, effects, and models.

System packages (Arch/CachyOS):

    sudo pacman -S --needed python tk libgl glu libxcb ffmpeg

Debian/Ubuntu:

    sudo apt install python3-venv python3-tk libgl1 libglib2.0-0 libxcb-cursor0 ffmpeg

Run from source. The launcher creates `.venv-linux` and installs `requirements.txt` on first use:

    cd SnapVanish
    ./AVVIA_LINUX.sh
    ./AVVIA_LINUX.sh --mode normal
    ./AVVIA_LINUX.sh --mode naruto
    ./AVVIA_LINUX.sh --mode goku
    ./AVVIA_LINUX.sh --camera 1 --width 1280 --height 720 --fps 30

Preview only, for an OBS Window Capture workflow:

    ./AVVIA_OBS.sh

Virtual camera through v4l2loopback:

    sudo modprobe v4l2loopback video_nr=10 card_label=SnapVanish exclusive_caps=1
    ./AVVIA_VIRTUAL.sh --virtual-device /dev/video10

Then select **SnapVanish** as the camera in your video-call or streaming app. Without the module the app still runs with the local preview only.

Use it in Discord (or Zoom, Meet, OBS):

    sudo modprobe v4l2loopback video_nr=10 card_label=SnapVanish exclusive_caps=1
    ./SnapVanish/dist/VanishCam --mode goku     # keep this window open

Discord -> User Settings -> Voice & Video -> Camera -> **SnapVanish**, then click
the video button in a call. Discord only lists the cameras that exist when it
builds its list, so load the module and start SnapVanish first, then press
Refresh. The SnapVanish preview window stays local; Discord receives the
processed frames from `/dev/video10` only.

The effects play on your normal speakers (Naruto: `assets/vanish.MP3`, Goku: the
synthesised Instant Transmission whoosh in `assets/goku_teleport.wav`). The sound
is not mixed into the virtual camera, so it is not sent to Discord; share the
system audio if you want viewers to hear it.

Build a standalone executable (from the repository root):

    ./BUILD_LINUX.sh
    ./SnapVanish/dist/VanishCam --mode normal

The executable is self-contained: the MediaPipe models and the audio/sprite assets are embedded, so `SnapVanish/models` is no longer needed at runtime.

Controls
Key	Action
Space	Capture the background again
V	Trigger an effect manually (every mode)
R	Reappear after vanishing
F	Toggle fullscreen
Q or Esc	Exit and release camera devices


Camera settings
.\AVVIA_LOCALE.bat --camera 1 --width 1280 --height 720 --fps 30
Use --gesture-debug to print gesture-recognition diagnostics in the terminal.
Technology
Python · OpenCV · MediaPipe · Real-time image processing · Virtual camera integration
Licensing and provenance
SnapVanish is based on an existing third-party webcam effects codebase. The upstream repository did not include an explicit license file when this document was prepared. Before publishing or distributing modified source code, obtain permission from the copyright holder and preserve any required notices and original Git authorship.

Third-party models, audio, and other assets may have separate license terms.
Responsible use
Only use camera and video effects with permission from the people involved. SnapVanish is designed for creative effects, demonstrations, and streaming—not impersonation or deceptive recordings.

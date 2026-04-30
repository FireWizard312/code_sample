Requirements for Project:
1 Raspberry Pi
1 Jetson Nano
1 Adafruit Neopixel Stick 8 5050 RGB LEDS
A pair of speakers
A webcam

Setup:
Install the following Python packagse: cv2, PyTorch, tvm, mobilenet_v2_tsm, PIL, numpy, onnx
Download and setup Raspotify on your Raspberry Pi, and plug it into the speaker system
Attach the webcamera to your Jetson Nano
Attach the LED lights to your Jetson Nano
Create a .env file and fill in your Spotify API client_id, client_secret, and refresh token

How to Run:
Run main.py on your Jetson Nano with Raspotify open on the Raspberry Pi

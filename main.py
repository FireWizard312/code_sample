import control
import cv2
from helperfunctions import get_transform, get_executor, image_ui_handler, process_output, image_ui_handler
import io
from mobilenet_v2_tsm import MobileNetV2
import numpy as np
import os
from PIL import Image, ImageOps
import time
import torch
import torch.onnx
import torchvision
import tvm
import tvm.contrib.graph_runtime as graph_runtime
import tvm.relay
from typing import Tuple
import urllib.request

SOFTMAX_THRES = 0
HISTORY_LOGIT = True
REFINE_OUTPUT = True
WINDOW_NAME = "Video Gesture Recognition"
n_still_frame = 0

#List of gestures, by number and name
categories = [
    "Doing other things",  # 0
    "Drumming Fingers",  # 1
    "No gesture",  # 2
    "Pulling Hand In",  # 3
    "Pulling Two Fingers In",  # 4
    "Pushing Hand Away",  # 5
    "Pushing Two Fingers Away",  # 6
    "Rolling Hand Backward",  # 7
    "Rolling Hand Forward",  # 8
    "Shaking Hand",  # 9
    "Sliding Two Fingers Down",  # 10
    "Sliding Two Fingers Left",  # 11
    "Sliding Two Fingers Right",  # 12
    "Sliding Two Fingers Up",  # 13
    "Stop Sign",  # 14
    "Swiping Down",  # 15
    "Swiping Left",  # 16
    "Swiping Right",  # 17
    "Swiping Up",  # 18
    "Thumb Down",  # 19
    "Thumb Up",  # 20
    "Turning Hand Clockwise",  # 21
    "Turning Hand Counterclockwise",  # 22
    "Zooming In With Full Hand",  # 23
    "Zooming In With Two Fingers",  # 24
    "Zooming Out With Full Hand",  # 25
    "Zooming Out With Two Fingers"  # 26
]

if __name__ == "__main__":
    print("Open camera...")
    cap = cv2.VideoCapture(0)
    
    print(cap)

    #Set a lower resolution for speed up
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    #Env variables
    full_screen = False
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 640, 480)
    cv2.moveWindow(WINDOW_NAME, 0, 0)
    cv2.setWindowTitle(WINDOW_NAME, WINDOW_NAME)


    t = None
    index = 0
    print("Build transformer...")
    transform = get_transform()
    print("Build Executor...")
    executor, ctx = get_executor()

    #Creates empty array buffers for the output of the model layers, so they can carry between frames and ensure the correct shapes
    buffer = (
        tvm.nd.empty((1, 3, 56, 56), ctx=ctx),
        tvm.nd.empty((1, 4, 28, 28), ctx=ctx),
        tvm.nd.empty((1, 4, 28, 28), ctx=ctx),
        tvm.nd.empty((1, 8, 14, 14), ctx=ctx),
        tvm.nd.empty((1, 8, 14, 14), ctx=ctx),
        tvm.nd.empty((1, 8, 14, 14), ctx=ctx),
        tvm.nd.empty((1, 12, 14, 14), ctx=ctx),
        tvm.nd.empty((1, 12, 14, 14), ctx=ctx),
        tvm.nd.empty((1, 20, 7, 7), ctx=ctx),
        tvm.nd.empty((1, 20, 7, 7), ctx=ctx)
    )

    
    gesture = 0
    history = [2]
    #raw model output history for smoothing
    history_logit = []

    last_cmd = time.time()
    i_frame = -1
    headers = control.getaheader
    print("Ready!")

    while True:
        i_frame += 1
        #Gets current frame from camera, skipping every other frame for better frame rate, then transform the image and runs it through the model to get the output
        _, img = cap.read()  # (480, 640, 3) 0 ~ 255
        if i_frame % 2 == 0:
            start_time = time.time()
            img_tran = transform([Image.fromarray(img).convert("RGB")])

            #Prepares input for TVM module, converting PyTorch tensor into TVM ndarray
            input_var = torch.autograd.Variable(img_tran.view(1, 3, img_tran.size(1), img_tran.size(2)))
            img_nd = tvm.nd.array(input_var.detach().numpy(), ctx=ctx)

            #Combines current input with previous buffers for a full input, then runs the model and gets the output, checking that the output is a tvm.nd.NDArray
            inputs: Tuple[tvm.nd.NDArray] = (img_nd,) + buffer
            outputs = executor(inputs)
            feat, buffer = outputs[0], outputs[1:]
            assert isinstance(feat, tvm.nd.NDArray)
            
            #If softmax threshold is enabled, verifies if the output is confident enough to change the current gesture, otherwise discarding current and keeping previous
            if SOFTMAX_THRES > 0:
                feat_np = feat.asnumpy().reshape(-1)
                feat_np -= feat_np.max()
                softmax = np.exp(feat_np) / np.sum(np.exp(feat_np))

                print(max(softmax))
                if max(softmax) > SOFTMAX_THRES:
                    idx_ = np.argmax(feat.asnumpy(), axis=1)[0]
                else:
                    idx_ = gesture
            else:
                idx_ = np.argmax(feat.asnumpy(), axis=1)[0]

            #If history logit is enabled, adds current output to the history, for more reliable predictions, then averages the history and takes the argmax of the average as the output
            if HISTORY_LOGIT:
                history_logit.append(feat.asnumpy())
                history_logit = history_logit[-12:]
                avg_logit = sum(history_logit)
                idx_ = np.argmax(avg_logit, axis=1)[0]

            #Processes the output for the current gesture and history of gestures
            gesture, history = process_output(idx_, history)
            
            #Checks current time, if an hour has passed, refresh the Spotify API header
            current_time = time.time()
            if current_time % 3600 == 0:
                headers = control.getaheader()

            #Checks if 2 seconds have passed since the last command, and if so, checks the gesture and sends the corresponding Spotify API request, then updates last_cmd and sets LED lights accordingly
            if current_time - last_cmd > 2:
                match gesture:
                    case 14: #Stop sign gesture
                            control.pause_music(headers)
                    case 20: #Thumbs up gesture
                            control.play_music(headers)
                    case 10: #Sliding two fingers up gesture
                            control.volume_down(headers)
                    case 13: #Sliding two fingers down gesture
                            control.volume_up(headers)
                    case 11: #Sliding two fingers left gesture
                            control.previous_song(headers)
                    case 12: #Sliding two fingers right gesture
                            control.next_song(headers)
                    case _:
                            pass
                    
                last_cmd = current_time
                control.volume_light()

            current_time = current_time - start_time

        #Handles the webcam UI, displaying current gesture, frame rate, and checking if user wants to quit or exit or enter full screen
        checker = image_ui_handler(img, gesture, current_time, categories, WINDOW_NAME, full_screen)
        if checker[0] == True:
            break
        full_screen = checker[1]


    cap.release()
    cv2.destroyAllWindows()
    exit()

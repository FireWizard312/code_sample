import control
import cv2
from helper import GroupResize, GroupCenterCrop, Stack, ToTorchFormatTensor, GroupNormalize, image_ui_handler
import io
from mobilenet_v2_tsm import MobileNetV2
import numpy as np
import onnx
from onnxsim import simplify
import os
import torch
import torch.onnx
import torchvision
import tvm
import tvm.contrib.graph_runtime as graph_runtime
import tvm.relay
from typing import Tuple
import urllib.request

def torch2tvm_module(torch_module: torch.nn.Module, torch_inputs: Tuple[torch.Tensor, ...], target: str) -> Tuple[str, tvm.module.Module, dict]:
    #Input: torch_module: torch.nn.Module, the PyTorch model that gets converted to TVM module, torch_inputs: Tuple[torch.Tesnor, ...], the input tensors, target: str, TVM compilation environment
    #Output: graph: str, the graph of the TVM module, tvm_module: tvm.module.Module, said module, params: dict, the parameters of said module
    #Description: Converts the PyTorch model to a TVM module through ONNX format, building the TVM module with optimization level 3

    #Sets the torch model into evaluation mode
    torch_module.eval()

    #Creates array for input names and shapes for TVM module
    input_names = []
    input_shapes = {}

    #Sets torch model to no gradient to save memory, then loops through input tensors to fill input names + shapes with format "i[index]"
    with torch.no_grad():
        for index, torch_input in enumerate(torch_inputs):
            name = "i" + str(index)
            input_names.append(name)
            input_shapes[name] = torch_input.shape

        #Creates binary file for model, then exports torch model to buffer in ONNX format with output "o[index]"
        buffer = io.BytesIO()
        torch.onnx.export(torch_module, torch_inputs, buffer, input_names=input_names, output_names=["o" + str(i) for i in range(len(torch_inputs))], opset_version=10)

        #Resets buffer back to beginning and loads the ONNX model, then simplifies model to avoid conversion bugs
        buffer.seek(0, 0)
        onnx_model = onnx.load_model(buffer)
        onnx_model, success = simplify(onnx_model)

        #Checks if simplification worked, if not, exits code
        assert success

        #Converts ONNX model to TVM relay module, 
        relay_module, params = tvm.relay.frontend.from_onnx(onnx_model, shape=input_shapes)
    
    #Builds TVM module with optimization level 3 for better graph optimization, then returns the output
    with tvm.relay.build_config(opt_level=3):
        graph, tvm_module, params = tvm.relay.build(relay_module, target, params=params)
    
    return graph, tvm_module, params

def torch2executor(torch_module: torch.nn.Module, torch_inputs: Tuple[torch.Tensor, ...], target: str) -> Tuple[callable, tvm.runtime.Context]:
    #Input: torch_module: torch.nn.Module, the PyTorch model that gets converted to TVM module, torch_inputs: Tuple[torch.Tesnor, ...], the input tensors, target: str, TVM compilation environment
    #Output: executor, the function that runs the TVM module, tvm.runtime.Context, the environment in which the TVM module runs
    #Description: Checks the computer for pre-existing TVM module files, loading them if they do exist and creating them if they do not. 
    #             Then, creates a runtime graph and a function to run the TVM module with given inputs, returning both function and graph

    #Creates file names for the TVM library, graph, and parameters
    prefix = f"mobilenet_tsm_tvm_{target}"
    lib_fname = f"{prefix}.tar"
    graph_fname = f"{prefix}.json"
    params_fname = f"{prefix}.params"

    #Checks if these files already exist, if so, loads the pre-existing data into the variables
    if os.path.exists(lib_fname) and os.path.exists(graph_fname) and os.path.exists(params_fname):
        with open(graph_fname, "rt") as f:
            graph = f.read()
        tvm_module = tvm.module.load(lib_fname)
        params = tvm.relay.load_param_dict(bytearray(open(params_fname, "rb").read()))

    #If the files do not exist, creates the TVM module from the torch inputs, then saves the library, graph, and parameters to the corresponding files for any repeated use
    else:
        graph, tvm_module, params = torch2tvm_module(torch_module, torch_inputs, target)
        tvm_module.export_library(lib_fname)
        with open(graph_fname, "wt") as f:
            f.write(graph)
        with open(params_fname, "wb") as f:
            f.write(tvm.relay.save_param_dict(params))

    #Checks if target is using cuda, and chooses GPU if so, CPU if not, using the selected option to create a TVM runtime graph, inputting all parameters
    ctx = tvm.gpu() if target.startswith("cuda") else tvm.cpu()
    graph_module = graph_runtime.create(graph, tvm_module, ctx)
    for pname, pvalue in params.items():
        graph_module.set_input(pname, pvalue)
    
    def executor(inputs: Tuple[tvm.nd.NDArray]) -> Tuple[tvm.nd.NDArray]:
        #Input: inputs: Tuple[tvm.nd.NDArray], the input tensors for the TVM module
        #Output: Tuple[tvm.nd.NDArray], the output tensors for the TVM
        #Description: Takes in the input for the graph module, runs the module, then returns the output tensors

        for index, value in enumerate(inputs):
            graph_module.set_input(index, value)
        graph_module.run()
        return tuple(graph_module.get_output(index) for index in range(len(inputs)))

    return executor, ctx


def get_executor(use_gpu:bool = True) -> Tuple[callable, tvm.runtime.Context]:
    #Input: use_gpu: bool, if GPU was used or not for module, default True
    #Output: executor: callable, function that runs the TVM module, ctx: tvm.runtime.Context, the environment in which the TVM module runs, with torch inputs and target set accordingly
    #Description: Initializes the PyTorch module and converts it to a TVM module, returning the executor and context

    #Sets torch_module to specifically MobileNetV2 with 27 classes
    torch_module = MobileNetV2(n_class=27)

    #Checks if pre-trained file exists, if not, downloads the file locally
    if not os.path.exists("mobilenetv2_jester_online.pth.tar"):
        print("Downloading PyTorch checkpoint...")
        url = "https://file.lzhu.me/projects/tsm/models/mobilenetv2_jester_online.pth.tar"
        urllib.request.urlretrieve(url, "./mobilenetv2_jester_online.pth.tar")

    #Loads the state dictionary of the PyTorch module from the file, then creates the tuple of torch inputs with batch size of 1
    torch_module.load_state_dict(torch.load("mobilenetv2_jester_online.pth.tar"))
    torch_inputs = (torch.rand(1, 3, 224, 224),
                    torch.zeros([1, 3, 56, 56]),
                    torch.zeros([1, 4, 28, 28]),
                    torch.zeros([1, 4, 28, 28]),
                    torch.zeros([1, 8, 14, 14]),
                    torch.zeros([1, 8, 14, 14]),
                    torch.zeros([1, 8, 14, 14]),
                    torch.zeros([1, 12, 14, 14]),
                    torch.zeros([1, 12, 14, 14]),
                    torch.zeros([1, 20, 7, 7]),
                    torch.zeros([1, 20, 7, 7]))
    
    #Checks if GPU is used, setting target to cuda if yes and ARM llvm if no, then calls torch2executor and returns the output of that function with the parameters
    if use_gpu:
        target = "cuda"
    else:
        target = "llvm -mcpu=cortex-a72 -target=armv7l-linux-gnueabihf"
    return torch2executor(torch_module, torch_inputs, target)

def transform(frame: np.ndarray) -> np.ndarray:
    #Input: frame: np.ndarray, input image from camera
    #Output: frame: np.ndarray, transformed image
    #Description: Transforms the input image to the format for the model, then returns the transofmred image

    # 480, 640, 3, 0 ~ 255
    frame = cv2.resize(frame, (224, 224))  # (224, 224, 3) 0 ~ 255
    frame = frame / 255.0  # (224, 224, 3) 0 ~ 1.0
    frame = np.transpose(frame, axes=[2, 0, 1])  # (3, 224, 224) 0 ~ 1.0
    frame = np.expand_dims(frame, axis=0)  # (1, 3, 480, 640) 0 ~ 1.0

    return frame


def get_transform() -> callable:
    #Input: Nothing
    #Output: transform: callable, the above function
    #Description: Creates the transformation function for input images, resizing to 256 and cropping center to 224, then noramlizing and returning the transformation function
    cropping = torchvision.transforms.Compose([
        GroupResize(256),
        GroupCenterCrop(224),
    ])

    transform = torchvision.transforms.Compose([
        cropping,
        Stack(roll=False),
        ToTorchFormatTensor(div=True),
        GroupNormalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return transform

def process_output(idx_: int, history: list) -> tuple:
    # Input: idx_: int, the output of current frame, history: list, the history of predictions
    # Output: tuple, the current prediction and history

    #Checks if outputs should be refined, if not, returns current values
    if not REFINE_OUTPUT:
        return idx_, history

    max_hist_len = 20  # max history buffer

    #Masks out illegal outputs, replacing them previous prediction
    if idx_ in [7, 8, 21, 22, 3]:
        idx_ = history[-1]

    #Change "no gesture" to "doing other things" to clean up output
    if idx_ == 0:
        idx_ = 2
    
    #Prevents quick changes in detected gesture by only allowing different predictions if previous prediction is repeated, otherwise forcing same prediction
    if idx_ != history[-1]:
        if not (history[-1] == history[-2]):
            idx_ = history[-1]
    
    #Adds current prediction to history, purging old predictions to keep max history buffer
    history.append(idx_)
    history = history[-max_hist_len:]

    #Returns current prediction and history
    return history[-1], history

def image_ui_handler(img: np.ndarray, idx: int, current_time: float, categories: list, WINDOW_NAME: str, full_screen: bool) -> Tuple[bool, bool]:
    #Input: img: numpy array, the image from the webcam; idx: int, the predicted gesture class; current_time: float, the current time; categories: list of strings, the list of gesture classes; WINDOW_NAME: string, the name of the OpenCV window; full_screen: bool, whether the OpenCV window is in full screen mode
    #Output: will_quit: bool, whether the user has quit the program; full screen: bool, whether the OpenCV window is in full screen mode
    #Description: Handles the OpenCV UI, such as webcam display, current FPS, and current gesture prediction, as well as handling key presses for quitting and toggling full screen mode
    img = cv2.resize(img, (640, 480))
    img = img[:, ::-1]
    height, width, _ = img.shape
    label = np.zeros([height // 10, width, 3]).astype("uint8") + 255

    cv2.putText(label, "Prediction: " + categories[idx],
                (0, int(height / 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 2)
    cv2.putText(label, "{:.1f} Vid/s".format(1 / current_time),
                (width - 170, int(height / 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 2)

    img = np.concatenate((img, label), axis=0)
    cv2.imshow(WINDOW_NAME, img)

    key = cv2.waitKey(1)
    if key & 0xFF == ord("q") or key == 27:  # exit
        control.ledoff()
        will_quit = True
    elif key == ord("F") or key == ord("f"):  # full screen
        print("Changing full screen option!")
        full_screen = not full_screen
        if full_screen:
            print("Setting FS!!!")
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                                    cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                                    cv2.WINDOW_NORMAL)
        will_quit = False
        
    return will_quit, full_screen
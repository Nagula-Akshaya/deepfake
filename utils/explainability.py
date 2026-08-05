import torch
from captum.attr import IntegratedGradients

def explain(model, input_tensor):
    ig = IntegratedGradients(model)
    attr = ig.attribute(input_tensor, target=0)
    return attr
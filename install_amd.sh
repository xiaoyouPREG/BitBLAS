#!/bin/bash

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

set -e

echo "Starting BitBLAS modern TileLang AMD installation script..."

echo "Installing Python requirements from requirements.txt..."
pip install -r requirements.txt

echo "BitBLAS now uses the standalone TileLang package; bundled 3rdparty/tvm is not built."

CUDA_DEVICE_ORDER_ENV="export CUDA_DEVICE_ORDER=PCI_BUS_ID"
if ! grep -qxF "$CUDA_DEVICE_ORDER_ENV" ~/.bashrc; then
    echo "$CUDA_DEVICE_ORDER_ENV" >> ~/.bashrc
    echo "Added CUDA_DEVICE_ORDER to ~/.bashrc"
else
    echo "CUDA_DEVICE_ORDER is already set in ~/.bashrc"
fi

echo "AMD installation script completed successfully."
